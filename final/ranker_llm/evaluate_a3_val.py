"""Score the frozen A3 VAL cohorts and summarize the A2 response failures."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import runpy
from statistics import mean, median
from types import SimpleNamespace
from zipfile import ZipFile

import joblib
import lightgbm
import numpy as np

from audit_a2 import audit
from prepare import FINAL, METHOD, POOL_DIR, ROOT, history_lengths, labels, payloads, snapshot
from run_classical import inputs, read_json, sha256


RUN = ROOT / "runs/run1_qwen"
METHODS = ("control", "lambdamart", "qwen")
BOOTSTRAP_SEED = 42
BOOTSTRAP_REPEATS = 1000


def verify_archive(path):
    with ZipFile(path) as archive:
        entries = [item.filename for item in archive.infolist() if not item.is_dir()]
        for name in entries:
            member = Path(name)
            if member.parts[0] != RUN.name or member.is_absolute() or ".." in member.parts:
                raise ValueError("Unexpected Colab ZIP path")
            if archive.read(name) != (RUN.parent / member).read_bytes():
                raise ValueError(f"Colab ZIP and imported artifact differ: {name}")
    return sha256(path)


def csv_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def rankings(rows):
    result = defaultdict(list)
    for row in rows:
        uid, asset = row["user_id"], row["ISIN"]
        if int(row["rank"]) != len(result[uid]) + 1 or asset in result[uid]:
            raise ValueError("Duplicate candidate or invalid rank")
        result[uid].append(asset)
    return result


def classify_failure(row):
    # Keep the strict parser's first error and refine only its two generic cases.
    if row["error"] == "Not strict JSON":
        return "output_cap" if row["hit_output_cap"] else "not_json"
    if row["error"] != "Require exactly ten string aliases":
        return row["error"]
    parsed = json.loads(row["text"])
    if not isinstance(parsed, list):
        return "not_list"
    if any(isinstance(value, list) for value in parsed):
        return "nested_list"
    if len(parsed) != 10:
        return "too_few" if len(parsed) < 10 else "too_many"
    return "non_string"


def summarize_failures(raw, lengths):
    by_type = defaultdict(list)
    for row in raw:
        if row["invalid"]:
            by_type[classify_failure(row)].append(row)
    categories = {}
    for name, rows in by_type.items():
        examples = []
        for row in rows[:2]:
            text = " ".join(row["text"].split())
            if len(text) > 300:
                text = text[:235] + " … " + text[-62:]
            examples.append({"id": row["id"], "text": text, "output_tokens": row["output_tokens"]})
        categories[name] = {"count": len(rows), "examples": examples}
    groups = {}
    for invalid, name in ((False, "valid"), (True, "invalid")):
        group = [row for row in raw if row["invalid"] == invalid]
        metrics = {"input_tokens": [row["input_tokens"] for row in group],
                   "history_length": [lengths[row["user_id"]] for row in group]}
        groups[name] = {"users": len(group), **{
            key: {"mean": mean(values), "median": median(values), "min": min(values), "max": max(values)}
            for key, values in metrics.items()
        }}
    return {"parser_errors": dict(Counter(row["error"] for row in raw if row["invalid"])),
            "types": categories, "groups": groups}


def frozen_model_rankings(past, cutoff, pool_rows, users):
    saved = ROOT / "lambdamart"
    manifest = read_json(saved / "manifest.json")
    if lightgbm.__version__ != manifest["lightgbm"]:
        raise ValueError("LightGBM version differs from A1")
    if any(sha256(saved / name) != expected for name, expected in manifest["files_sha256"].items()):
        raise ValueError("LambdaMART model or fitted encoder changed")
    pool = defaultdict(list)
    for row in pool_rows:
        pool[row["user_id"]].append((row["ISIN"], row["source"]))
    records = list(payloads(past, pool, users, cutoff, "VAL"))
    encoder = joblib.load(saved / "train_encoder.joblib")
    features = encoder.transform(records)
    booster = lightgbm.Booster(model_file=str(saved / "model.txt"))
    scores = np.asarray(booster.predict(features, num_threads=manifest["training"]["threads"]))
    if not np.isfinite(scores).all() or scores.shape != (20 * len(users),):
        raise ValueError("Invalid LambdaMART scores")
    result = {}
    for uid, row in zip(users, scores.reshape(-1, 20), strict=True):
        isins = [isin for isin, _ in pool[uid]]
        ranked = sorted(zip(isins, row, strict=True), key=lambda item: (-item[1], item[0]))
        result[uid] = [isin for isin, _ in ranked[:10]]
    return result, manifest


def measures(values, nonempty):
    return {"users": len(values), "buyers": int(nonempty.sum()),
            "all": float(values.mean()), "nonempty": float(values[nonempty].mean())}


def interval(values):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(len(values), size=(BOOTSTRAP_REPEATS, len(values)))
    limits = np.quantile(values[indices].mean(axis=1), (0.025, 0.975)).tolist()
    return {"delta": float(values.mean()), "ci": limits}


def paired(method, reference, nonempty):
    differences = method - reference
    buyer_diff = differences[nonempty]
    better = int((buyer_diff > 1e-12).sum())
    worse = int((buyer_diff < -1e-12).sum())
    return {"all": interval(differences), "nonempty": interval(buyer_diff),
            "better": better, "worse": worse, "tied": len(buyer_diff) - better - worse}


def check_summary(value, recorded):
    if (value["users"] != recorded["users"] or value["buyers"] != recorded["nonempty_truth_users"]
            or abs(value["all"] - recorded["ndcg_at_10"]) > 1e-12
            or abs(value["nonempty"] - recorded["ndcg_at_10_nonempty"]) > 1e-12):
        raise ValueError("Recomputed metrics differ from frozen VAL metrics")


def score_val(raw, starter_path=None, source_dir=None):
    protocol, starter_path, source = inputs(starter_path, source_dir)
    settings = protocol["windows"]["val"]
    cutoff = settings["cutoff"]
    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    user_file = FINAL / settings["users_file"]
    if sha256(user_file) != settings["users_sha256"]:
        raise ValueError("VAL users file changed")
    all_users = user_file.read_text(encoding="utf-8").splitlines()
    users = [row["user_id"] for row in raw]
    past, events = snapshot(source, cutoff)
    lengths = history_lengths(past, events, all_users)
    if users != [uid for uid in all_users if lengths[uid] >= 10]:
        raise ValueError("A2 users differ from the VAL 10+ segment")
    truth, end = labels(starter, source, cutoff, settings["horizon_days"])
    if end != settings["end_exclusive"] or len(past.assets) != settings["eligible_assets"]:
        raise ValueError("Unexpected VAL protocol")

    teams = FINAL / "outputs/val" / METHOD
    control_file = POOL_DIR / "val_matched_top10.csv"
    pool_file = POOL_DIR / "val.csv"
    pool_manifest = read_json(POOL_DIR / "manifest.json")["val"]
    if sha256(control_file) != pool_manifest["matched_sha256"] or sha256(pool_file) != pool_manifest["pool_sha256"]:
        raise ValueError("A1 VAL control or pool changed")
    team = rankings(csv_rows(teams / "predictions.csv"))
    control = rankings(csv_rows(control_file))
    pool_rows = csv_rows(pool_file)
    pool = rankings(pool_rows)
    lm, lm_manifest = frozen_model_rankings(past, cutoff, pool_rows, users)
    if lm_manifest["val_pool_sha256"] != sha256(pool_file):
        raise ValueError("LambdaMART A1 pool differs")
    qwen = {row["user_id"]: row["ranking"] for row in raw}
    if list(team) != all_users or list(control) != users or list(pool) != users:
        raise ValueError("Frozen VAL cohorts differ")
    if qwen != rankings(csv_rows(RUN / "val/predictions.csv")):
        raise ValueError("Qwen predictions differ from the raw journal")
    for row in raw:
        uid = row["user_id"]
        if control[uid] != team[uid] or control[uid] != pool[uid][:10] or len(pool[uid]) != 20:
            raise ValueError("A1 matched control or candidate pool differs for a user")
        for ranks in (lm[uid], qwen[uid]):
            if len(ranks) != 10 or len(set(ranks)) != 10 or not set(ranks) <= set(pool[uid]):
                raise ValueError("Invalid ranking on the frozen pool")
        if row["fallback"] and qwen[uid] != control[uid]:
            raise ValueError("Fallback differs from matched control")

    def scores(ranked, cohort):
        return np.array([starter.ndcg10(ranked[uid], truth.get(uid, set())) for uid in cohort])

    buyers = np.array([bool(truth.get(uid)) for uid in users])
    valid = np.array([not row["invalid"] for row in raw])
    original = dict(zip(METHODS, (scores(order, users) for order in (control, lm, qwen)), strict=True))
    subgroups = {}
    for name, selected in (("segment", np.ones(len(users), dtype=bool)), ("valid_only", valid)):
        masked = {method: values[selected] for method, values in original.items()}
        subgroups[name] = {
            "metrics": {method: measures(values, buyers[selected]) for method, values in masked.items()},
            "paired": {f"{a}_minus_{b}": paired(masked[a], masked[b], buyers[selected])
                       for a, b in (("qwen", "control"), ("qwen", "lambdamart"), ("lambdamart", "control"))},
        }
    training = lm_manifest["training"]
    chosen = next(row for row in training["grid"] if row["id"] == training["selected_configuration"])
    check_summary(subgroups["segment"]["metrics"]["control"], training["matched_control"])
    check_summary(subgroups["segment"]["metrics"]["lambdamart"], chosen["metrics"])

    all_buyers = np.array([bool(truth.get(uid)) for uid in all_users])
    baseline = scores(team, all_users)
    hybrid = scores(team | qwen, all_users)
    check_summary(measures(baseline, all_buyers), read_json(teams / "metrics.json"))
    if not np.isclose((hybrid - baseline).mean(), (original["qwen"] - original["control"]).sum() / len(all_users)):
        raise ValueError("Full-cohort effect differs from the segment replacement")
    return {"failures": summarize_failures(raw, lengths), "subgroups": subgroups, "full_val": {
        "team": measures(baseline, all_buyers), "hybrid": measures(hybrid, all_buyers),
        "paired": paired(hybrid, baseline, all_buyers),
    }}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Compare the imported files with the original Colab ZIP")
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    archive_sha = verify_archive(args.archive) if args.archive else None
    verified = audit(RUN, "run1_qwen")
    raw = [json.loads(line) for line in (RUN / "val/raw_generations.jsonl").read_bytes().splitlines()]
    result = score_val(raw, args.starter, args.data_dir)
    result["run"] = {"status": verified["status"], "val": verified["stages"]["val"],
                     "colab_zip_sha256": archive_sha}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
