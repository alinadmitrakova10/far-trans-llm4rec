"""Reproduce the June result, tune the paired encoders on VAL, then score DEV."""

import argparse
from collections import Counter, defaultdict
from datetime import date
import hashlib
from importlib.metadata import version
from itertools import chain, islice
import json
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from time import perf_counter
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from asset_vectors import QWEN, file_hash, qwen_vectors, tfidf_vectors

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1]
sys.path.insert(0, str(FINAL / "scripts"))

from classical_data import load_window
from diagnostic_positions import rankings as saved_rankings
import ppr
import repeat_pop
from run_classical import read_json, write_json
from validate_predictions import HEADER, validate
from csv import DictWriter

STARTER = FINAL / "vendor/hw9/daria/hw9_ranker/vendor/far-trans/starter.py"
PROTOCOL = FINAL / "DEV_PROTOCOL.json"
GRID = HERE / "GRID.json"
ENCODERS = {"tfidf": tfidf_vectors, "qwen": qwen_vectors}
FIELDS = ("assetCategory", "assetSubCategory", "sector", "industry")
JUNE_EXPECTED = {"tfidf": 0.022469373300076603, "qwen": 0.027606846837472356}
CONTROL = "repeat_ppr_cap"
TOP_DEPTH = 20


def fingerprints():
    return {path.name: file_hash(path) for path in (PROTOCOL, GRID, STARTER, Path(__file__),
                                                     HERE / "asset_vectors.py")}


def write_csv(path, records, fields=None):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = DictWriter(stream, fieldnames=fields or list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def clean(value):
    stripped = value.strip()
    return "[MISSING]" if stripped.casefold() in {"", "not_available", "nan"} else stripped


def descriptions(starter, data_dir, ids, assets, cutoff):
    # HW9 resolves conflicting values at the latest snapshot day field by field.
    # Eligibility and the latest snapshot day come from the starter.
    dates = {isin: row["timestamp"][:10] for isin, row in assets.items()}
    snapshot_values = defaultdict(lambda: [set() for _ in FIELDS])
    for row in starter.rows(data_dir / "asset_information.csv"):
        isin, stamp = row["ISIN"], row["timestamp"][:10]
        if stamp < cutoff and dates.get(isin) == stamp:
            for values, field in zip(snapshot_values[isin], FIELDS, strict=True):
                values.add(clean(row[field]))
    rows, conflicts = [], Counter()
    for isin in ids:
        fields = {}
        for field, values in zip(FIELDS, snapshot_values[isin], strict=True):
            if not values:
                raise ValueError(f"No pre-cutoff snapshot for {isin}")
            conflicts[field] += len(values) > 1
            fields[field] = next(iter(values)) if len(values) == 1 else "[MISSING]"
        rows.append(fields)
    texts = ["\n".join(f"{key}={value}" for key, value in row.items()) for row in rows]
    return texts, [row["assetCategory"] for row in rows], dict(conflicts)


def june_data(starter, data_dir, bundle, frozen):
    with ZipFile(bundle) as archive:
        protocol = json.loads(archive.read("protocol.json"))
    checksum = protocol.pop("protocol_hash")
    if (checksum != frozen["hw2_protocol_hash"]
            or hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest() != checksum
            or protocol["source_sha256"] != frozen["source_csv_sha256"]):
        raise ValueError("June protocol or data differs from HW9")
    cutoff = protocol["cutoff"]
    horizon = (date.fromisoformat(protocol["end_exclusive"]) - date.fromisoformat(cutoff)).days
    assets, profiles, history, truth, end, _ = starter.load_data(data_dir, cutoff, horizon)
    users = starter.select_users(profiles, history, "warm", 100, None)
    if (users != protocol["users"] or sorted(assets) != protocol["eligible_assets"]
            or end != protocol["end_exclusive"] or sum(bool(truth.get(uid)) for uid in users) != 11):
        raise ValueError("Starter did not reproduce the frozen June cohort")
    return SimpleNamespace(starter=starter, users=users, assets=sorted(assets), raw_assets=assets,
                           history=history, cutoff=date.fromisoformat(cutoff)), truth


def fit_vectors(texts, args):
    matrices, timings = {}, {}
    for method, encode in ENCODERS.items():
        details = {"settings": QWEN} if method == "qwen" else {}
        start = perf_counter()
        vectors = np.asarray(encode(texts, details, args) if method == "qwen"
                             else encode(texts, details), dtype=np.float64)
        normalize = perf_counter()
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise ValueError(f"Invalid asset vectors for {method}")
        matrices[method] = vectors / norms
        details["fit_seconds"] = perf_counter() - start
        details["normalization_seconds"] = perf_counter() - normalize
        details["embedding_seconds"] = details.get("tokenization_seconds", 0) + details.get(
            "forward_and_pool_seconds", details.get("fit_transform_seconds", 0))
        details["vector_shape"] = list(vectors.shape)
        timings[method] = details
    return matrices, timings


def prepare_profiles(data, half_life):
    start = perf_counter()
    positions = {isin: index for index, isin in enumerate(data.assets)}
    prepared = []
    for uid in data.users:
        items = sorted(data.history[uid])
        weights = None
        if half_life is not None:
            ages = np.array([(data.cutoff - date.fromisoformat(data.latest_buy[uid][isin])).days
                             for isin in items])
            if np.any(ages < 1):
                raise ValueError("Profile contains Buy history at or after cutoff")
            weights = np.exp2(-(ages - ages.min()) / half_life)
        prepared.append(([positions[isin] for isin in items], weights))
    return prepared, perf_counter() - start


def rank(data, matrix, profiles, popularity, prefixes=None):
    start = perf_counter()
    tie_order = np.arange(len(data.assets))
    pools = []
    for index, (items, weights) in enumerate(profiles):
        profile = np.average(matrix[items], axis=0, weights=weights)
        norm = np.linalg.norm(profile)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("Invalid user profile norm")
        cosine = np.clip(np.einsum("ij,j->i", matrix, profile / norm), -1.0, 1.0)
        rounded = np.fromiter((round(float(score), 12) for score in cosine), float, count=len(cosine))
        candidates = np.lexsort((tie_order, -popularity, -rounded))
        if prefixes is None:
            order = candidates[:TOP_DEPTH]
        else:
            prefix = prefixes[index]
            novel = (ix for ix in candidates if data.assets[ix] not in data.history[data.users[index]])
            order = chain(prefix, islice(novel, TOP_DEPTH - len(prefix)))
        pools.append([data.assets[ix] for ix in order])
    return pools, perf_counter() - start


def evaluate(data, truth, pools):
    records = []
    for uid, pool in zip(data.users, pools, strict=True):
        if len(pool) != TOP_DEPTH or len(set(pool)) != TOP_DEPTH:
            raise ValueError("Expected 20 distinct candidates")
        all_truth = truth.get(uid, set())
        repeat = all_truth.intersection(data.history[uid])
        new = all_truth - repeat
        hits = all_truth.intersection(pool)
        records.append({
            "user_id": uid,
            "relevant_count": len(all_truth),
            "ndcg_at_10": data.starter.ndcg10(pool, all_truth),
            "ndcg_at_10_new": data.starter.ndcg10(pool, new),
            "relevant_repeat": len(repeat),
            "relevant_new": len(new),
            "hits_at_20": len(hits),
            "hits_at_20_repeat": len(hits & repeat),
            "hits_at_20_new": len(hits & new),
            "hits_at_10_new": len(new.intersection(pool[:10])),
        })
    summary = data.starter.aggregate(records)
    counts = {key: sum(row[key] for row in records) for key in list(records[0])[4:]}
    relevant = sum(row["relevant_count"] for row in records)
    summary.update({
        "relevant_count": relevant,
        **counts,
        "recall_at_20": counts["hits_at_20"] / relevant,
        "recall_at_20_repeat": counts["hits_at_20_repeat"] / counts["relevant_repeat"],
        "recall_at_20_new": counts["hits_at_20_new"] / counts["relevant_new"],
        "recall_at_10_new": counts["hits_at_10_new"] / counts["relevant_new"],
        "ndcg_at_10_new": sum(row["ndcg_at_10_new"] for row in records) / len(records),
        "ndcg_at_10_new_nonempty": sum(row["ndcg_at_10_new"] for row in records) /
                                   sum(row["relevant_new"] > 0 for row in records),
    })
    return summary, records


def save(root, method, data, result, pools, timing, split):
    directory = root / method
    directory.mkdir()
    stats, records = result
    predictions = directory / "predictions.csv"
    write_csv(predictions, (dict(zip(HEADER, (method, uid, rank, isin), strict=True))
                            for uid, pool in zip(data.users, pools, strict=True)
                            for rank, isin in enumerate(pool[:10], 1)), HEADER)
    write_csv(directory / "per_user.csv", records)
    if split == "june":
        status = validate(predictions, data.users, set(data.assets), method)
    else:
        status = json.loads(subprocess.check_output(
            [sys.executable, str(FINAL / "scripts/validate_predictions.py"),
             split, str(predictions), "--method", method], text=True))
    report = {**stats, **timing, "prediction_validation": status}
    write_json(directory / "metrics.json", report)
    print(f"{split} {method}: {stats['ndcg_at_10']:.12f}", flush=True)
    return report


def team_hybrid(data, truth, split, cap):
    lock = read_json(FINAL / "results/hw9_extension_val.json")
    params = read_json(FINAL / "results/stage5_val_lock.json")["candidates"][CONTROL]["params"]
    if lock["decision_v2"] != CONTROL or params["cap"] != cap:
        raise ValueError("Locked team method differs from the requested control")
    start = perf_counter()
    own = repeat_pop.fit(data, params)
    prefix_fit_seconds = perf_counter() - start
    pagerank = ppr.fit(data, params["base"])
    fit_seconds = perf_counter() - start
    team_top10 = saved_rankings(split, CONTROL, data.users)
    asset_index = data.asset_index
    start = perf_counter()
    prefixes, pools = [], []
    changed_top10, changed_prefix = 0, 0
    for uid, seen, candidates in zip(data.users, own(), pagerank(), strict=True):
        local_prefix = seen[:cap]
        saved = [asset_index[isin] for isin in team_top10[uid]]
        prefix = saved[:len(local_prefix)]
        blocked = set(seen)
        if not set(prefix) <= blocked or set(saved[len(prefix):]) & blocked:
            raise ValueError("The saved team Top-10 does not respect the frozen Buy prefix")
        changed_prefix += prefix != local_prefix
        ppr_order = list(candidates)
        live_order = (ix for ix in ppr_order if ix not in blocked)
        live_fill = list(islice(live_order, 10 - len(prefix)))
        blocked.update(live_fill)
        live_top10 = local_prefix + live_fill + list(islice(
            (ix for ix in data.popularity if ix not in blocked), 10 - len(prefix) - len(live_fill)))
        changed_top10 += live_top10 != saved

        # Preserve the published predictions when platform-dependent PPR ties differ.
        # Only the unsaved ranks 11–20 are extended with the local frozen PPR.
        blocked = set(seen) | set(saved)
        tail = list(islice((ix for ix in ppr_order if ix not in blocked), TOP_DEPTH - len(saved)))
        blocked.update(tail)
        tail.extend(islice((ix for ix in data.popularity if ix not in blocked),
                           TOP_DEPTH - len(saved) - len(tail)))
        prefixes.append(prefix)
        pools.append([data.assets[ix] for ix in saved + tail])
    recommend_seconds = perf_counter() - start
    return prefixes, pools, {
        "params": params, "fit_seconds": fit_seconds,
        "recommend_seconds": recommend_seconds, "embedding_seconds": 0.0,
        "prefix_fit_seconds": prefix_fit_seconds,
        "top10_source": "published team predictions",
        "tail_source": "frozen PPR and popularity after the published Top-10",
        "local_ppr_top10_different_users": changed_top10,
        "local_repeat_prefix_different_users": changed_prefix,
    }


def donor_rows(categories, seed):
    groups = defaultdict(list)
    for index, category in enumerate(categories):
        groups[category].append(index)
    rng = np.random.Generator(np.random.PCG64(seed))
    donors = np.arange(len(categories))
    for category in sorted(groups):
        indices = groups[category]
        if len(indices) > 1:
            donors[indices] = rng.permutation(indices)
    return donors


def bootstrap(candidate, reference, settings, metric="ndcg_at_10", nonempty=False):
    if any(a["user_id"] != b["user_id"] or a["relevant_count"] != b["relevant_count"]
           for a, b in zip(candidate, reference, strict=True)):
        raise ValueError("Bootstrap requires aligned users and truth counts")
    delta = np.array([a[metric] - b[metric]
                      for a, b in zip(candidate, reference, strict=True)
                      if not nonempty or a["relevant_count"]])
    rng = np.random.default_rng(settings["seed"])
    draws = rng.integers(len(delta), size=(settings["replicates"], len(delta)))
    ci = np.quantile(delta[draws].mean(axis=1), settings["percentiles"])
    return {"users": len(delta), "delta": float(delta.mean()), "ci_95": ci.tolist()}


def run_trial(data, truth, matrices, popularity, half_life, prefixes=None):
    profiles, profile_time = prepare_profiles(data, half_life)
    results = {}
    for method, matrix in matrices.items():
        pools, elapsed = rank(data, matrix, profiles, popularity, prefixes)
        results[method] = (evaluate(data, truth, pools), pools, {
            "profile_half_life_days": half_life,
            "profile_preparation_seconds": profile_time,
            "recommend_seconds": elapsed,
        })
    return results


def run_window(args, directory, data, truth, categories, matrices, timings, popularity, grid):
    split = args.stage
    prefixes, team_pools, team_timings = team_hybrid(data, truth, split, grid["hybrid"]["repeat_cap"])
    control = evaluate(data, truth, team_pools)
    metrics = {CONTROL: save(directory, CONTROL, data, control, team_pools, team_timings, split)}
    records = {CONTROL: control[1]}
    families = {"standalone": None, "new_fill": prefixes}
    choices, trials = {}, {}
    if split == "dev":
        lock = read_json(args.output / "val/selection.json")
        choices = lock["choices"]
    for family, prefix in families.items():
        candidates = grid["profile_half_life_days"] if split == "val" else [choices[family]]
        best_score, best_result = -1.0, None
        trials[family] = []
        for half_life in candidates:
            trial = run_trial(data, truth, matrices, popularity, half_life, prefix)
            scores = {method: value[0][0]["ndcg_at_10"] for method, value in trial.items()}
            joint = sum(scores.values()) / len(scores)
            trials[family].append({"half_life_days": half_life, "ndcg_at_10_all": scores,
                                   "selection_score": joint})
            if joint > best_score:
                best_score, best_result = joint, trial
                choices[family] = half_life
        for method, (result, pools, speed) in best_result.items():
            name = method if prefix is None else f"{CONTROL}_{method}_new"
            speed.update(timings[method])
            speed["fit_seconds"] += speed["profile_preparation_seconds"]
            if prefix is not None:
                speed["shared_team_prefix_fit_seconds"] = team_timings["prefix_fit_seconds"]
                speed["fit_seconds"] += team_timings["prefix_fit_seconds"]
            metrics[name] = save(directory, name, data, result, pools, speed, split)
            records[name] = result[1]

    if split == "val":
        write_json(directory / "selection.json", {"fingerprints": fingerprints(), "choices": choices,
                                                  "trials": trials, "split": split})
        return metrics, choices, {}

    profile, profile_time = prepare_profiles(data, choices["standalone"])
    for seed in grid["ablation_seeds"]:
        start = perf_counter()
        donor = donor_rows(categories, seed)
        permuted = matrices["qwen"][donor]
        elapsed = perf_counter() - start
        method = f"qwen_shuffled_{seed}"
        pools, recommend_seconds = rank(data, permuted, profile, popularity)
        metrics[method] = save(directory, method, data, evaluate(data, truth, pools), pools,
                               {"seed": seed, "donors_changed": int(np.count_nonzero(donor != np.arange(len(donor)))),
                                "vectors_changed": int(np.any(permuted != matrices["qwen"], axis=1).sum()),
                                "embedding_seconds": timings["qwen"]["embedding_seconds"],
                                "permutation_seconds": elapsed,
                                "fit_seconds": timings["qwen"]["fit_seconds"] + profile_time + elapsed,
                                "recommend_seconds": recommend_seconds}, split)
        write_csv(directory / method / "donors.csv",
                  [{"ISIN": isin, "category": categories[i], "donor_ISIN": data.assets[donor[i]]}
                   for i, isin in enumerate(data.assets)])

    settings = grid["bootstrap"]
    pairwise = {"qwen_minus_tfidf": {
        "all": bootstrap(records["qwen"], records["tfidf"], settings),
        "nonempty": bootstrap(records["qwen"], records["tfidf"], settings, nonempty=True),
    }}
    for method in ENCODERS:
        name = f"{CONTROL}_{method}_new"
        pairwise[f"{name}_minus_control"] = {
            "all": bootstrap(records[name], records[CONTROL], settings),
            "new_at_original_ranks": bootstrap(records[name], records[CONTROL], settings,
                                               metric="ndcg_at_10_new"),
        }
    return metrics, choices, pairwise


def hardware():
    result = {"platform": platform.platform(), "architecture": platform.machine(),
              "python": platform.python_version(), "device": "CPU", "gpu_used": False,
              "packages": {name: version(name) for name in
                           ("numpy", "scipy", "scikit-learn", "torch", "transformers", "tokenizers")}}
    if sys.platform == "darwin":
        report = subprocess.check_output(["system_profiler", "SPHardwareDataType", "-json"], text=True)
        mac = json.loads(report)["SPHardwareDataType"][0]
        result.update({"machine": mac["machine_name"], "chip": mac["chip_type"]})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("june", "val", "dev"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--june-bundle", type=Path)
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--model-dir", type=Path)
    model.add_argument("--allow-download", action="store_true")
    args = parser.parse_args()
    frozen, grid = read_json(PROTOCOL), read_json(GRID)
    if file_hash(STARTER) != frozen["starter"]["upstream_sha256"]:
        raise ValueError("Vendored starter does not match the pinned upstream commit")
    for filename, checksum in frozen["source_csv_sha256"].items():
        if file_hash(args.data_dir / filename) != checksum:
            raise ValueError(f"{filename} differs from the frozen source")
    if args.stage == "june":
        if args.june_bundle is None:
            parser.error("--june-bundle is required for June")
        starter = SimpleNamespace(**runpy.run_path(str(STARTER)))
        data, truth = june_data(starter, args.data_dir, args.june_bundle, frozen)
    else:
        gate = read_json(args.output / "june/summary.json")
        if not gate["passed"] or gate["fingerprints"] != fingerprints():
            raise ValueError("A matching successful June run is required")
        if args.stage == "dev":
            lock = read_json(args.output / "val/selection.json")
            if (lock["fingerprints"] != fingerprints() or lock["split"] != "val"
                    or set(lock["choices"]) != {"standalone", "new_fill"}
                    or not all(choice in grid["profile_half_life_days"] for choice in lock["choices"].values())):
                raise ValueError("DEV requires the matching frozen VAL settings")
        data, truth = load_window(args.stage, frozen["windows"][args.stage], STARTER, args.data_dir)

    directory = args.output / args.stage
    directory.mkdir(parents=True)
    cutoff = data.cutoff.isoformat()
    texts, categories, conflicts = descriptions(data.starter, args.data_dir, data.assets,
                                                  data.raw_assets, cutoff)
    scores = data.starter.popularity_scores(data.history, data.assets)
    popularity = np.array([scores[isin] for isin in data.assets])
    with threadpool_limits(limits=1):
        matrices, timings = fit_vectors(texts, args)
        if args.stage == "june":
            methods = {}
            trial = run_trial(data, truth, matrices, popularity, None)
            for method, (result, pools, speed) in trial.items():
                speed.update(timings[method])
                speed["fit_seconds"] += speed["profile_preparation_seconds"]
                methods[method] = save(directory, method, data, result, pools, speed, args.stage)
            deviations = {method: methods[method]["ndcg_at_10"] - score
                          for method, score in JUNE_EXPECTED.items()}
            passed = all(abs(delta) < 1e-12 for delta in deviations.values())
            extra = {"expected_ndcg_at_10": JUNE_EXPECTED, "deviations": deviations, "passed": passed}
        else:
            methods, choices, pairwise = run_window(args, directory, data, truth, categories,
                                                      matrices, timings, popularity, grid)
            extra = {"selected_half_life_days": choices, "pairwise": pairwise}
            if args.stage == "dev":
                extra["val_selection_sha256"] = file_hash(args.output / "val/selection.json")
                extra["ablation_seed_means"] = {
                    metric: float(np.mean([methods[f"qwen_shuffled_{seed}"][metric]
                                           for seed in grid["ablation_seeds"]]))
                    for metric in ("ndcg_at_10", "ndcg_at_10_nonempty", "recall_at_20",
                                   "recall_at_20_repeat", "recall_at_20_new")
                }
    write_json(directory / "summary.json", {
        "stage": args.stage, "cutoff": cutoff, "fingerprints": fingerprints(), "hardware": hardware(),
        "max_metadata_timestamp": max(row["timestamp"] for row in data.raw_assets.values()),
        "category_sizes": dict(sorted(Counter(categories).items())), "conflicting_fields": conflicts,
        "methods": methods, **extra,
    })
    if args.stage == "june" and not passed:
        parser.exit(1, f"June result did not reproduce. See {directory / 'summary.json'}\n")


if __name__ == "__main__":
    main()
