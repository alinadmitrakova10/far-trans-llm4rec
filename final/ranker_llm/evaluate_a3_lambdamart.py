"""Evaluate the preregistered team v3 with the frozen A1 LambdaMART."""
import argparse
from collections import defaultdict
from pathlib import Path
import runpy
from time import perf_counter
from types import SimpleNamespace

import joblib
import lightgbm
import numpy as np
from scipy.sparse import issparse

from evaluate_a3_val import check_summary, csv_rows, measures, paired, rankings
from prepare import FINAL, METHOD, POOL_DIR, ROOT, bounded_transactions, history_lengths, payloads, snapshot
from run_classical import inputs, read_json, save, sha256
from validate_predictions import window_reference


V3 = "repeat_ppr_cap10_lmart10"
VAL_MIN_DELTA = 0.001


def load_model():
    folder = ROOT / "lambdamart"
    manifest = read_json(folder / "manifest.json")
    if lightgbm.__version__ != manifest["lightgbm"]:
        raise ValueError("LightGBM version differs from A1")
    for name, expected in manifest["files_sha256"].items():
        if sha256(folder / name) != expected:
            raise ValueError(f"Frozen LambdaMART artifact changed: {name}")
    return manifest, joblib.load(folder / "train_encoder.joblib"), lightgbm.Booster(
        model_file=str(folder / "model.txt"))


def frozen_rankings(window, users):
    meta = read_json(POOL_DIR / "manifest.json")[window]
    pool_path = POOL_DIR / f"{window}.csv"
    control_path = POOL_DIR / f"{window}_matched_top10.csv"
    if sha256(pool_path) != meta["pool_sha256"] or sha256(control_path) != meta["matched_sha256"]:
        raise ValueError(f"{window}: frozen pool or matched control changed")
    pool_rows = csv_rows(pool_path)
    pool_isins = rankings(pool_rows)
    pool = defaultdict(list)
    for row in pool_rows:
        pool[row["user_id"]].append((row["ISIN"], row["source"]))

    team_folder = FINAL / "outputs" / window / METHOD
    team_path = team_folder / "predictions.csv"
    team = rankings(csv_rows(team_path))
    selected = list(pool)
    if (list(team) != users or len(selected) != meta["users"]
            or any(len(team[uid]) != 10 for uid in users)):
        raise ValueError(f"{window}: frozen cohort or team ranking differs")
    header, *team_rows = team_path.read_bytes().splitlines(keepends=True)
    selected_bytes = {uid.encode() for uid in selected}
    team_subset = header + b"".join(row for row in team_rows if row.split(b",", 2)[1] in selected_bytes)
    if control_path.read_bytes() != team_subset:
        raise ValueError(f"{window}: matched control differs from team ranking")
    if any(len(pool_isins[uid]) != 20 or pool_isins[uid][:10] != team[uid] for uid in selected):
        raise ValueError(f"{window}: pool does not extend the frozen team top 10")
    return meta, pool, team, team_folder


def explain_failure(selected, buyers, baseline, challenger, pool, full_ranking, truth, assets,
                    encoder, booster, features, threads):
    differences = challenger - baseline
    losses = np.flatnonzero(buyers & (differences < -1e-12))
    if not len(losses):
        raise ValueError("No negative buyer difference is available for the registered example")
    ix = min(losses, key=lambda i: (differences[i], selected[i]))
    uid = selected[ix]
    batch = features[ix * 20:(ix + 1) * 20]
    contributions = booster.predict(batch, pred_contrib=True, num_threads=threads)
    if issparse(contributions):
        contributions = contributions.toarray()
    feature_names = encoder.feature_names()
    reranked = full_ranking[uid]
    relevant = truth[uid]
    initial_index = {isin: i for i, (isin, _) in enumerate(pool[uid])}
    pool_rows = []
    for original_rank, (isin, source) in enumerate(pool[uid], 1):
        new_rank = reranked.index(isin) + 1
        row = {"isin": isin, "name": assets[isin].get("assetName", ""),
               "source": source, "initial_rank": original_rank, "lmart_rank": new_rank,
               "bought": isin in relevant}
        if row["bought"] and new_rank > original_rank:
            # Contrast with up to two candidates that actually overtook this asset.
            candidate_index = original_rank - 1
            overtakers = [other for other in reranked[:new_rank - 1] if initial_index[other] > candidate_index]
            row["comparisons"] = []
            for other in overtakers[:2]:
                other_index = initial_index[other]
                impact = contributions[candidate_index][:-1] - contributions[other_index][:-1]
                if len(impact) != len(feature_names):
                    raise ValueError("Contribution dimensions differ from the frozen encoder")
                worst = sorted(np.flatnonzero(impact < 0), key=lambda i: (impact[i], i))[:3]
                row["comparisons"].append({"isin": other, "negative_score_contributions": [
                    {"feature": feature_names[i], "delta": float(impact[i]),
                     "candidate_value": float(batch[candidate_index, i]),
                     "comparison_value": float(batch[other_index, i])}
                    for i in worst
                ]})
        pool_rows.append(row)
    return {"user_id": uid, "control": float(baseline[ix]), "lambdamart": float(challenger[ix]),
            "delta": float(differences[ix]), "bought_outside_pool": sorted(relevant - {r["isin"] for r in pool_rows}),
            "pool": pool_rows}


def evaluate_window(window, settings, starter, data_dir, model):
    manifest, encoder, booster = model
    users, eligible = window_reference(window)
    meta, pool, team, team_folder = frozen_rankings(window, users)
    if window == "val" and meta["pool_sha256"] != manifest["val_pool_sha256"]:
        raise ValueError("LambdaMART A1 VAL pool differs")
    threads = manifest["training"]["threads"]
    cutoff = settings["cutoff"]
    started = perf_counter()
    past, events = snapshot(data_dir, cutoff)
    snapshot_seconds = perf_counter() - started
    lengths = history_lengths(past, events, users)
    selected = [uid for uid in users if lengths[uid] >= 10]
    if list(pool) != selected or set(past.assets) != eligible:
        raise ValueError(f"{window}: A1 history segment or eligible assets differ")

    started = perf_counter()
    records = list(payloads(past, pool, selected, cutoff, window.upper()))
    features = encoder.transform(records)
    feature_seconds = perf_counter() - started
    started = perf_counter()
    scores = np.asarray(booster.predict(features, num_threads=threads))
    predict_seconds = perf_counter() - started
    if not np.isfinite(scores).all() or scores.shape != (20 * len(selected),):
        raise ValueError(f"{window}: unexpected LambdaMART predictions")

    started = perf_counter()
    full_ranking = {}
    for uid, row in zip(selected, scores.reshape(-1, 20), strict=True):
        ranked = sorted(zip(pool[uid], row, strict=True), key=lambda item: (-item[1], item[0][0]))
        full_ranking[uid] = [candidate[0] for candidate, _ in ranked]
    v3 = team | {uid: row[:10] for uid, row in full_ranking.items()}
    rank_seconds = perf_counter() - started

    with bounded_transactions(starter.load_data, settings["end_exclusive"]):
        assets, _, _, truth, end, _ = starter.load_data(data_dir, cutoff, settings["horizon_days"])
    if end != settings["end_exclusive"] or set(assets) != eligible:
        raise ValueError(f"{window}: unexpected evaluation window")
    relevant = [truth.get(uid, set()) for uid in users]
    buyers = np.array([bool(items) for items in relevant])
    baseline = np.array([starter.ndcg10(team[uid], items) for uid, items in zip(users, relevant, strict=True)])
    challenger = np.array([starter.ndcg10(v3[uid], items) for uid, items in zip(users, relevant, strict=True)])
    in_segment = np.array([uid in pool for uid in users])
    seg_old, seg_new, seg_buyers = baseline[in_segment], challenger[in_segment], buyers[in_segment]
    if int(seg_buyers.sum()) != meta["nonempty"] or int(buyers.sum()) != settings["nonempty_truth_users"]:
        raise ValueError(f"{window}: buyer counts differ from the frozen protocol")
    compare = {
        "segment": {"control": measures(seg_old, seg_buyers), "lambdamart": measures(seg_new, seg_buyers),
                    "paired": paired(seg_new, seg_old, seg_buyers)},
        "full": {"team": measures(baseline, buyers), "v3": measures(challenger, buyers),
                 "paired": paired(challenger, baseline, buyers)},
    }
    check_summary(compare["full"]["team"], read_json(team_folder / "metrics.json"))
    if window == "val":
        training = manifest["training"]
        chosen = next(row for row in training["grid"] if row["id"] == training["selected_configuration"])
        check_summary(compare["segment"]["control"], training["matched_control"])
        check_summary(compare["segment"]["lambdamart"], chosen["metrics"])
    else:
        compare["failure"] = explain_failure(selected, seg_buyers, seg_old, seg_new, pool, full_ranking,
                                             truth, past.assets, encoder, booster, features, threads)

    per_user = [{"user_id": uid, "relevant_count": len(items), "ndcg_at_10": float(score)}
                for uid, items, score in zip(users, relevant, challenger, strict=True)]
    metrics = {**starter.aggregate(per_user), **compare,
               "timing": {"past_snapshot_s": snapshot_seconds, "features_s": feature_seconds,
                          "predict_s": predict_seconds, "rank_s": rank_seconds, "threads": threads}}
    save(window, V3, SimpleNamespace(users=users, assets=eligible), (metrics, per_user, [v3[uid] for uid in users]))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    protocol, starter_path, data_dir = inputs(args.starter, args.data_dir)
    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    model = load_model()
    val = evaluate_window("val", protocol["windows"]["val"], starter, data_dir, model)
    val_delta = val["full"]["paired"]["all"]["delta"]
    print(f"VAL whole cohort delta: {val_delta:+.9f} (threshold +{VAL_MIN_DELTA:g})", flush=True)
    if val_delta < VAL_MIN_DELTA:
        print("v3 did not pass VAL. DEV confirmation was skipped.", flush=True)
        return
    dev = evaluate_window("dev", protocol["windows"]["dev"], starter, data_dir, model)
    dev_delta = dev["full"]["paired"]["all"]["delta"]
    print(f"DEV whole cohort delta: {dev_delta:+.9f}. v3 accepted: {dev_delta > 0}", flush=True)


if __name__ == "__main__":
    main()
