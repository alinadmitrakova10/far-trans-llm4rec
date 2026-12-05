"""Generate one frozen repeat_ppr_cap10 submission without accessing labels."""
import argparse
from contextlib import contextmanager
import csv
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import threadpoolctl

from repro_environment import capture_environment

from submission_protocol import (
    FILENAMES, FINAL, HERE, STARTER, check_sources, load_lock, load_starter, pre_cutoff_data,
    read_protocol, sha256,
)

sys.path.insert(0, str(FINAL / "scripts"))
from classical_data import matrix
from stage5_caps import fit_rankings, recommend_rankings
from validate_predictions import HEADER, validate


REFERENCE_ENVIRONMENT = HERE / "reference_environment.json"


def prepare_features(starter, users, assets, profiles, history, events, cutoff):
    warm = [uid for uid in users if uid in profiles and history.get(uid)]
    columns = sorted(assets)
    asset_index = {isin: i for i, isin in enumerate(columns)}
    train_users = sorted(set(history) | set(events))
    user_index = {uid: i for i, uid in enumerate(train_users)}
    binary = matrix([history.get(uid, {}) for uid in train_users], asset_index)
    binary.data.fill(1)
    latest_buy = {}
    for uid in warm:
        latest = {}
        for day, isin, kind in events[uid]:
            if kind == "Buy":
                latest[isin] = max(latest.get(isin, day), day)
        latest_buy[uid] = latest
    popularity = starter.order(starter.popularity_scores(history, assets))
    return SimpleNamespace(users=warm, assets=columns, asset_index=asset_index, history=history,
                           latest_buy=latest_buy, cutoff=date.fromisoformat(cutoff), binary_buy=binary,
                           user_rows=np.array([user_index[uid] for uid in warm], dtype=np.intp),
                           popularity=[asset_index[isin] for isin in popularity]), popularity


@contextmanager
def reserve_output(out, meta, force, inputs):
    if (out.name == ".submission.lock" or out.resolve() == meta.resolve()
            or {out.resolve(), meta.resolve()} & {path.resolve() for path in inputs}):
        raise ValueError("Output and run_meta.json must be distinct from each other and from the inputs")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock = out.parent / ".submission.lock"
    lock.open("x", encoding="utf-8").close()
    try:
        if not force:
            for path in (out, meta):
                if path.exists():
                    raise FileExistsError(f"{path} already exists; pass --force to replace it")
        yield
    finally:
        lock.unlink()


def generate(args):
    start = perf_counter()
    meta = args.out.with_name("run_meta.json")
    inputs = [args.protocol, args.users, STARTER, REFERENCE_ENVIRONMENT,
              HERE / "frozen_config.json", HERE / "frozen_config.sha256",
              *(args.data_dir / name for name in FILENAMES)]
    with reserve_output(args.out, meta, args.force, inputs):
        with TemporaryDirectory(prefix=".submission-", dir=args.out.parent) as temp:
            return run(args, Path(temp), meta, start)


def run(args, temp, meta, start):
    load_start = perf_counter()
    config, config_hash = load_lock()
    method = config["method_name"] if args.method_name is None else args.method_name
    if not method or method != method.strip() or any(character in method for character in ",\r\n"):
        raise ValueError("--method-name must be a single nonempty CSV label without commas")
    protocol, users = read_protocol(args.protocol, args.users)
    source_hashes = check_sources(args.data_dir, protocol.source_hashes)
    starter = load_starter(config["starter_lf_sha256"])
    assets, profiles, history, events, excluded = pre_cutoff_data(starter, args.data_dir, protocol, events=True)
    timings = {"load_s": perf_counter() - load_start}
    source_meta = {"protocol_sha256": sha256(args.protocol), "users_sha256": sha256(args.users),
                   "dataset_sha256": source_hashes, "dataset_hashes_checked": sorted(protocol.source_hashes),
                   "config_sha256": config_hash, "starter_sha256": sha256(STARTER),
                   "starter_lf_sha256": config["starter_lf_sha256"]}
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=FINAL, check=True,
                            text=True, capture_output=True).stdout.strip()

    clock = perf_counter()
    data, popularity = prepare_features(starter, users, assets, profiles, history, events, protocol.cutoff)
    timings["preprocess_s"] = perf_counter() - clock

    params = config["parameters"]
    with threadpoolctl.threadpool_limits(limits=config["native_threads"]):
        clock = perf_counter()
        fitted = fit_rankings("repeat_ppr_cap", params, data) if data.users else None
        timings["fit_s"] = perf_counter() - clock

        clock = perf_counter()
        warm_rankings, additions = recommend_rankings(data, params["cap"], *fitted) if fitted else ([], [])
        ranked = dict(zip(data.users, warm_rankings, strict=True))
        cold_users = len(users) - len(data.users)
        cold_ranking = popularity[:10]
        timings["recommend_s"] = perf_counter() - clock

    environment = capture_environment()
    reference = json.loads(REFERENCE_ENVIRONMENT.read_bytes())
    blas_matches = environment["blas"] == reference["blas"]
    if not blas_matches:
        print("Warning: BLAS differs from the submission dry-run environment; "
              "verify row-level parity before submitting.", file=sys.stderr)

    clock = perf_counter()
    staged = temp / "predictions.csv"
    with staged.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for uid in users:
            writer.writerows((method, uid, rank, isin)
                             for rank, isin in enumerate(ranked.get(uid, cold_ranking), 1))
    validation = validate(staged, users, set(assets), method)
    output_hash = sha256(staged)
    timings["write_validate_hash_s"] = perf_counter() - clock
    result = {
        "method": method, "protocol_schema": protocol.schema, "cutoff": protocol.cutoff,
        "horizon_days": protocol.horizon_days, "end_exclusive": protocol.end_exclusive, "cohort": protocol.cohort,
        "users": len(users), "eligible_assets": len(assets), "warm_users": len(data.users),
        "cold_start_users": cold_users, "users_with_popularity_fill": cold_users + sum(n > 0 for n in additions),
        "popularity_slots": 10 * cold_users + sum(additions), "excluded_pre_cutoff_rows": excluded,
        "parameters": params, "selection_commit": config["selection_commit"], "git_commit": commit,
        "versions": environment["versions"], "environment": environment,
        "blas_matches_reference": blas_matches, "reference_environment_sha256": sha256(REFERENCE_ENVIRONMENT),
        "inputs": source_meta, "predictions_sha256": output_hash, "validation": validation,
        "timings_seconds": timings,
    }
    staged.replace(args.out)
    timings["end_to_end_s"] = perf_counter() - start
    meta_staged = temp / "run_meta.json"
    meta_staged.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    meta_staged.replace(meta)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "protocol", "users", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--method-name", help="CSV method label (default: repeat_ppr_cap10)")
    parser.add_argument("--force", action="store_true", help="Replace existing predictions and run metadata")
    args = parser.parse_args()
    try:
        result = generate(args)
    except (OSError, ValueError, OverflowError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Submission error: {error}\n")
    print(f"{result['method']}: {result['users']} users, {result['cold_start_users']} cold-start users, "
          f"{result['popularity_slots']} popularity slots, {result['timings_seconds']['end_to_end_s']:.3f}s")
    print(f"Predictions: {args.out} | metadata: {args.out.with_name('run_meta.json')}")


if __name__ == "__main__":
    main()
