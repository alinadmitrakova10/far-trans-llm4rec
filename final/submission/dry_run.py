"""Check frozen VAL/DEV parity and exercise a synthetic FKN-style package."""
import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import random
import subprocess
import sys

from submission_protocol import (
    FINAL, HERE, Protocol, check_sources, load_lock, load_starter, pre_cutoff_data, read_protocol, sha256,
)


VALIDATOR = FINAL / "scripts/validate_predictions.py"


def execute(script, *args):
    return subprocess.run([sys.executable, "-B", str(script), *map(str, args)], check=True, text=True,
                          capture_output=True).stdout


def prediction_args(data_dir, protocol, users, out):
    return ("--data-dir", data_dir, "--protocol", protocol, "--users", users, "--out", out)


def produce(data_dir, protocol, users, out):
    try:
        execute(HERE / "make_predictions.py", *prediction_args(data_dir, protocol, users, out))
    except subprocess.CalledProcessError as error:
        raise ValueError(error.stderr or error.stdout) from error
    return json.loads(out.with_name("run_meta.json").read_bytes())


def sorted_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = [(r["user_id"], int(r["rank"]), r["ISIN"]) for r in csv.DictReader(stream)]
    return sorted(rows)


def check_team(window, data_dir, work, starter, method):
    protocol_path = FINAL / "DEV_PROTOCOL.json"
    users_path = FINAL / f"users_{window}.txt"
    out = work / window / "predictions.csv"
    meta = produce(data_dir, protocol_path, users_path, out)
    reference = FINAL / "outputs" / window / "repeat_ppr_cap"
    actual = sorted_rows(out)
    if actual != sorted_rows(reference / "predictions.csv"):
        raise ValueError(f"{window}: candidate ISIN or rank differs from the frozen team output")
    validation = json.loads(execute(VALIDATOR, window, out, "--method", method))
    protocol, users = read_protocol(protocol_path, users_path)
    _, _, _, truth, _, _ = starter.load_data(data_dir, protocol.cutoff, protocol.horizon_days)
    ranks = {uid: [] for uid in users}
    for uid, _, isin in actual:
        ranks[uid].append(isin)
    records = [{"relevant_count": len(truth.get(uid, ())), "ndcg_at_10": starter.ndcg10(row, truth.get(uid, set()))}
               for uid, row in ranks.items()]
    metrics = starter.aggregate(records)
    expected = json.loads((reference / "metrics.json").read_bytes())
    for key in ("ndcg_at_10", "ndcg_at_10_nonempty"):
        if abs(metrics[key] - expected[key]) > 1e-9:
            raise ValueError(f"{window}: {key} differs from the frozen metric")
    return {"parity": "exact user/rank/ISIN", "metrics": metrics, "validator": validation, "run_meta": meta}


def synthetic(data_dir, work, starter, method):
    work.mkdir(parents=True)
    cutoff, horizon = date(2021, 8, 1), 60
    protocol_path, users_path = work / "protocol.json", work / "users.txt"
    payload = {"cutoff": cutoff.isoformat(), "horizon_days": horizon,
               "end_exclusive": (cutoff + timedelta(days=horizon)).isoformat(), "cohort": "warm",
               "k": 10, "repeat_allowed": True, "empty_truth": "zero in primary mean",
               "users_file": "users.txt", "source_sha256": check_sources(data_dir, {})}
    protocol = Protocol("fkn_style", payload["cutoff"], horizon, payload["end_exclusive"],
                        "warm", None, payload["source_sha256"])
    assets, profiles, history, _, _ = pre_cutoff_data(starter, data_dir, protocol)
    warm = sorted(starter.select_users(profiles, history, "warm", None, None))
    users = random.Random(42).sample(warm, 500)
    users_path.write_text("\n".join(users) + "\n", encoding="utf-8", newline="\n")
    payload.update(users=500, users_sha256=sha256(users_path), eligible_assets=len(assets),
                   selection="Synthetic random sample of 500 as-of warm users, seed 42")
    protocol_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    out = work / "predictions.csv"
    meta = produce(data_dir, protocol_path, users_path, out)
    validation = json.loads(execute(VALIDATOR, "external", out, "--method", method,
                                    "--protocol", protocol_path, "--users", users_path, "--data-dir", data_dir))
    return {"validator": validation, "run_meta": meta}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path, help="Fresh artifact directory")
    args = parser.parse_args()
    config, _ = load_lock()
    starter = load_starter(config["starter_lf_sha256"])
    method = config["method_name"]
    args.work_dir.mkdir(parents=True)
    checks = {}
    for window in ("dev", "val"):
        checks[window] = check_team(window, args.data_dir, args.work_dir, starter, method)
    checks["synthetic"] = synthetic(args.data_dir, args.work_dir / "synthetic", starter, method)
    report = args.work_dir / "dry_run.json"
    report.write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, result in checks.items():
        timing = result["run_meta"]["timings_seconds"]["end_to_end_s"]
        metric = result.get("metrics", {}).get("ndcg_at_10")
        print(f"{name}: {result['validator']['status']}, {timing:.3f}s, all={metric}")
    print(report)


if __name__ == "__main__":
    main()
