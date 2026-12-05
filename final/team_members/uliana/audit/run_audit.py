"""Reproduce the frozen team DEV configuration and score the earlier HOLD window."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[2]
sys.path.insert(0, str(FINAL / "scripts"))

import classical_data
from report_classical import baseline_predictions, time_baseline
from run_classical import BASELINES, read_json, sha256, write_json
from stage5_caps import evaluate as evaluate_cap
from validate_predictions import HEADER, validate

PROTOCOL_PATH = FINAL / "DEV_PROTOCOL.json"
CAP_LOCK = FINAL / "results/stage5_val_lock.json"
HOLD_LOCK = HERE / "hold_lock.json"
SCORES = ("ndcg_at_10", "ndcg_at_10_nonempty")
CONTROL = "repeat_ppr_cap"
CAPS = (CONTROL, "repeat_pop_cap")
CUTOFF = "2021-03-01"
DAYS = 60


def check_inputs(source, starter):
    frozen = read_json(PROTOCOL_PATH)
    if sha256(starter) != frozen["starter"]["sha256"]:
        raise ValueError("Starter SHA-256 differs")
    for name, digest in frozen["source_csv_sha256"].items():
        if sha256(source / name) != digest:
            raise ValueError(f"{name}: source SHA-256 differs")
    return frozen


def freeze(args, protocol):
    starter = SimpleNamespace(**runpy.run_path(str(args.starter)))
    june = read_json(args.hw2_protocol)
    declared = june.pop("protocol_hash")
    if (hashlib.sha256(json.dumps(june, sort_keys=True).encode()).hexdigest() != declared
            or declared != protocol["hw2_protocol_hash"]):
        raise ValueError("HW2 exclusion cohort differs from the frozen source")
    excluded = set(june["users"])
    if len(june["users"]) != len(excluded) or len(excluded) != protocol["hw2_users_excluded"]:
        raise ValueError("HW2 must contain exactly 100 unique IDs")
    assets, profiles, history, truth, end, _ = starter.load_data(args.data_dir, CUTOFF, DAYS)
    warm = starter.select_users(profiles, history, "warm", 0, None)
    available = [uid for uid in warm if uid not in excluded]
    users = available[:protocol["rules"]["user_cap"]]
    if len(users) != protocol["rules"]["user_cap"]:
        raise ValueError("Insufficient warm users")
    user_path = args.output / "users_hold.txt"
    user_path.parent.mkdir(parents=True, exist_ok=True)
    user_path.write_text("\n".join(users) + "\n", encoding="utf-8", newline="\n")
    lock = {
        "cutoff": CUTOFF, "horizon_days": DAYS, "end_exclusive": end,
        "user_order": protocol["rules"]["user_order"], "seed": protocol["rules"]["seed"],
        "hw2_protocol_hash": declared, "hw2_users_excluded": len(excluded),
        "hw2_users_in_warm": len(set(warm) & excluded), "warm_users": len(warm),
        "warm_users_after_hw2_exclusion": len(available), "users": len(users),
        "users_sha256": sha256(user_path), "eligible_assets": len(assets),
        "nonempty_truth_users": sum(bool(truth.get(uid)) for uid in users),
        "relevant_pairs": sum(len(truth.get(uid, ())) for uid in users),
        "cap_lock_sha256": sha256(CAP_LOCK),
        "caps": read_json(CAP_LOCK)["chosen_caps"],
        "dev_protocol_sha256": sha256(PROTOCOL_PATH),
    }
    write_json(args.output / "hold_lock.json", lock)
    print(json.dumps(lock, indent=2))


def hold_reference(args):
    lock = read_json(HOLD_LOCK)
    if (read_json(args.output / "hold_lock.json") != lock
            or sha256(args.output / "users_hold.txt") != lock["users_sha256"]
            or sha256(CAP_LOCK) != lock["cap_lock_sha256"]
            or sha256(PROTOCOL_PATH) != lock["dev_protocol_sha256"]):
        raise ValueError("HOLD must match the preregistered cohort and team parameter lock")
    out = args.output / "hold" / "starter"
    subprocess.run([
        sys.executable, "-B", str(args.starter), "run", "--data-dir", str(args.data_dir),
        "--output-dir", str(out), "--cutoff", lock["cutoff"],
        "--horizon-days", str(lock["horizon_days"]),
        "--cohort", "warm", "--users-file", str(args.output / "users_hold.txt"),
        "--candidate-count", "50",
    ], check=True)
    baseline = read_json(out / "protocol.json")
    users = (args.output / "users_hold.txt").read_text().splitlines()
    eligible = set(baseline["eligible_assets"])
    if (baseline["users"] != users or len(set(users)) != lock["users"]
            or len(eligible) != lock["eligible_assets"] or baseline["end_exclusive"] != lock["end_exclusive"]
            or baseline["source_sha256"] != read_json(PROTOCOL_PATH)["source_csv_sha256"]):
        raise ValueError("Starter HOLD protocol differs from the preregistration")
    return lock, out, (users, eligible)


def compare_rows(local, reference):
    with local.open(newline="") as a, reference.open(newline="") as b:
        rows, expected = list(csv.reader(a)), list(csv.reader(b))
    return {
        "reference_sha256": sha256(reference), "byte_identical": local.read_bytes() == reference.read_bytes(),
        "same_ordered_rows": rows == expected,
        "changed_rows": sum(x != y for x, y in zip(rows, expected)) + abs(len(rows) - len(expected)),
    }


def save_method(output, method, data, truth, rows, timings):
    directory = output / method
    directory.mkdir()
    predictions = directory / "predictions.csv"
    with predictions.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        writer.writerows(rows)
    status = validate(predictions, data.users, set(data.assets), method)
    records = []
    for index, uid in enumerate(data.users):
        relevant = truth.get(uid, set())
        ranking = [row[3] for row in rows[index * 10:(index + 1) * 10]]
        records.append((uid, len(relevant), data.starter.ndcg10(ranking, relevant)))
    with (directory / "per_user.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("user_id", "relevant_count", "ndcg_at_10"))
        writer.writerows(records)
    metrics = data.starter.aggregate([
        {"relevant_count": n, "ndcg_at_10": score} for _, n, score in records
    ])
    report = {**metrics, **timings, "predictions_sha256": sha256(predictions), "validation": status}
    return report, records, predictions


def score_window(args, protocol):
    hold = args.stage == "hold"
    output = args.output / args.stage
    if hold:
        if output.exists():
            raise ValueError("HOLD output directory already exists")
        settings, baseline_dir, reference = hold_reference(args)
        with patch.object(classical_data, "window_reference", return_value=reference):
            data, truth = classical_data.load_window("hold", settings, args.starter, args.data_dir)
        cap_params = settings["caps"]
    else:
        baseline_dir = args.baseline_dir
        data, truth = classical_data.load_window("dev", protocol["windows"]["dev"], args.starter, args.data_dir)
        cap_params = read_json(CAP_LOCK)["chosen_caps"]
        output.mkdir(parents=True)
    chosen = (CONTROL,) if not hold else CAPS
    if any(cap_params[method]["cap"] != 10 for method in chosen):
        raise ValueError("Expected the frozen cap=10")
    baseline_rows, _ = baseline_predictions(baseline_dir, data.users, set(data.assets))
    baseline_metrics = read_json(baseline_dir / "metrics.json")["methods"]
    measurements, per_user = {}, {}
    for method in (*BASELINES, *chosen):
        if method in BASELINES:
            rows = baseline_rows[method]
            times = time_baseline(method, data, rows)
        else:
            metrics, _, ranks = evaluate_cap(method, cap_params[method], data, truth)
            rows = [(method, uid, rank, isin)
                    for uid, items in zip(data.users, ranks, strict=True)
                    for rank, isin in enumerate(items, 1)]
            times = {key: metrics[key] for key in ("params", "fit_seconds", "recommend_seconds")}
        run, per_user[method], path = save_method(output, method, data, truth, rows, times)
        if method in BASELINES and any(abs(run[key] - baseline_metrics[method][key]) > 1e-12 for key in SCORES):
            raise ValueError(f"{method}: saved rankings do not reproduce the starter metrics")
        if not hold:
            ref = FINAL / "outputs" / "dev" / (method if method == CONTROL else "baselines")
            reference_metrics = read_json(ref / "metrics.json")
            if method in BASELINES:
                reference_metrics = reference_metrics["methods"][method]
                run["prediction_comparison"] = {"reference": "original team CSV not published"}
            else:
                run["prediction_comparison"] = compare_rows(path, ref / "predictions.csv")
            run["team_metric_deltas"] = {key: run[key] - reference_metrics[key] for key in SCORES}
        measurements[method] = run
        print(args.stage, method, f"{run['ndcg_at_10']:.12f}", flush=True)

    result = {
        "protocol": args.stage, "python": platform.python_version(), "system": platform.platform(),
        "base_predictions_sha256": sha256(baseline_dir / "predictions.csv"),
        "measurements": measurements,
    }
    if hold:
        interval = {}
        for reference in ("latest_buy_or_sell", "repeat_pop_cap"):
            pairs = zip(per_user[CONTROL], per_user[reference], strict=True)
            diffs = [(a[1], a[2] - b[2]) for a, b in pairs if a[:2] == b[:2]]
            if len(diffs) != len(data.users):
                raise ValueError("Paired users and truth counts differ")
            interval[reference] = {}
            for scope in ("all", "nonempty"):
                delta = np.array([diff for count, diff in diffs if scope == "all" or count])
                picks = np.random.default_rng(42).integers(0, len(delta), size=(1000, len(delta)))
                limits = np.quantile(delta[picks].mean(axis=1), [.025, .975])
                interval[reference][scope] = {"users": len(delta), "delta": float(delta.mean()),
                                              "ci95": limits.tolist()}
        result.update(hold_lock_sha256=sha256(HOLD_LOCK), paired=interval)
    write_json(output / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "dev", "hold"))
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hw2-protocol", type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    args = parser.parse_args()
    if args.stage == "freeze" and args.hw2_protocol is None:
        parser.error("freeze requires --hw2-protocol")
    if args.stage == "dev" and args.baseline_dir is None:
        parser.error("dev requires --baseline-dir")
    if sys.flags.hash_randomization != 1 or os.environ.get("PYTHONHASHSEED") != "42":
        parser.error("Start Python with PYTHONHASHSEED=42")
    protocol = check_inputs(args.data_dir, args.starter)
    with threadpool_limits(limits=1):
        if args.stage == "freeze":
            freeze(args, protocol)
        else:
            score_window(args, protocol)


if __name__ == "__main__":
    main()
