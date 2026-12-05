"""Validate a single-method prediction file against a frozen starter window."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys


PROJECT = Path(__file__).resolve().parents[1]
HEADER = ("method", "user_id", "rank", "ISIN")
RANKS = tuple(str(rank) for rank in range(1, 11))


def window_reference(window):
    frozen = json.loads((PROJECT / "DEV_PROTOCOL.json").read_bytes())
    settings = frozen["windows"][window]
    users_file = (PROJECT / settings["users_file"]).read_bytes()
    if hashlib.sha256(users_file).hexdigest() != settings["users_sha256"]:
        raise ValueError(f"{window}: users file SHA-256 differs")
    users = users_file.decode("utf-8").splitlines()
    path = PROJECT / "outputs" / window / "baselines/protocol.json"
    baseline = json.loads(path.read_bytes())
    protocol_hash = baseline.pop("protocol_hash")
    actual_hash = hashlib.sha256(json.dumps(baseline, sort_keys=True).encode()).hexdigest()
    assets = set(baseline["eligible_assets"])
    if (actual_hash != protocol_hash or baseline["cutoff"] != settings["cutoff"]
            or baseline["end_exclusive"] != settings["end_exclusive"]
            or baseline["source_sha256"] != frozen["source_csv_sha256"]
            or users != baseline["users"] or len(set(users)) != len(users)
            or len(users) != settings["users"] or len(assets) != settings["eligible_assets"]):
        raise ValueError(f"{window}: baseline protocol differs from the frozen window")
    return users, assets


def validate(path, users, eligible, expected_method=None):
    expected_users = set(users)
    methods, rankings = set(), {}
    with path.open(encoding="utf-8", newline="") as stream:
        rows = csv.reader(stream)
        if tuple(next(rows, ())) != HEADER:
            raise ValueError(f"{path}: expected header {','.join(HEADER)}")
        for line, row in enumerate(rows, 2):
            if len(row) != len(HEADER):
                raise ValueError(f"{path}:{line}: expected four fields")
            method, user, rank, isin = row
            if not method or method != method.strip() or user not in expected_users or isin not in eligible:
                raise ValueError(f"{path}:{line}: invalid method, user or eligible ISIN")
            if rank not in RANKS:
                raise ValueError(f"{path}:{line}: rank must be 1..10")
            methods.add(method)
            entries = rankings.setdefault(user, {})
            if rank in entries or isin in entries.values():
                raise ValueError(f"{path}:{line}: duplicate rank or ISIN")
            entries[rank] = isin
    if len(methods) != 1 or (expected_method is not None and methods != {expected_method}):
        raise ValueError(f"{path}: expected a single method ({expected_method or 'any name'})")
    if set(rankings) != expected_users or any(len(row) != 10 for row in rankings.values()):
        raise ValueError(f"{path}: incomplete user or rank coverage")
    return {
        "method": methods.pop(), "status": "passed", "users": len(rankings),
        "rows": sum(map(len, rankings.values())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val", "dev", "external"))
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--method")
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--users", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.window == "external":
            if not (args.protocol and args.users and args.data_dir):
                raise ValueError("external requires --protocol, --users and --data-dir")
            sys.path.insert(0, str(PROJECT / "submission"))
            from submission_protocol import check_sources, load_lock, load_starter, pre_cutoff_data, read_protocol

            protocol, users = read_protocol(args.protocol, args.users)
            check_sources(args.data_dir, protocol.source_hashes)
            config, _ = load_lock()
            starter = load_starter(config["starter_lf_sha256"])
            assets, _, _, _, _ = pre_cutoff_data(starter, args.data_dir, protocol)
            reference = users, set(assets)
        else:
            if args.protocol or args.users or args.data_dir:
                raise ValueError("Use external to supply a protocol, user list and data directory")
            reference = window_reference(args.window)
        print(json.dumps(validate(args.predictions, *reference, args.method)))
    except (OSError, ValueError, OverflowError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
