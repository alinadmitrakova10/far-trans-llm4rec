"""Freeze candidate pools and train LambdaMART using only train/VAL supervision."""

import argparse
from contextlib import contextmanager
import csv
from datetime import date, timedelta
from itertools import islice
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
from threadpoolctl import threadpool_limits

from paths import FINAL, HW8, POOL_DIR, ROOT, WORK
from classical_data import matrix
from input_contract import common_payload
import pools
import ppr
import repeat_pop
from run_classical import inputs, read_json, sha256, write_json
from validate_predictions import window_reference


METHOD = "repeat_ppr_cap"
VAL_LIMIT = "2021-07-01"
TRAIN_CUTS = ("2021-01-01", "2021-03-01")


@contextmanager
def bounded_transactions(function, end_exclusive):
    """Reject future transactions by date before returning rows to the algorithm."""
    namespace = function.__globals__
    original = namespace["rows"]

    def rows(path):
        for row in original(path):
            if path.name != "transactions.csv" or row["timestamp"][:10] < end_exclusive:
                yield row

    namespace["rows"] = rows
    try:
        yield
    finally:
        namespace["rows"] = original


def snapshot(source, cutoff):
    past = pools.load_slice(source, cutoff)
    if past.truth is not None:
        raise ValueError("Past snapshot unexpectedly contains labels")
    with bounded_transactions(pools.starter.scan_recent_events, cutoff):
        events = pools.starter.scan_recent_events(source, cutoff, past.assets)
    return past, events


def labels(starter, source, cutoff, horizon):
    end = (date.fromisoformat(cutoff) + timedelta(days=horizon)).isoformat()
    if cutoff not in (*TRAIN_CUTS, "2021-05-01") or end > VAL_LIMIT:
        raise ValueError("Label access is restricted to train and VAL")
    with bounded_transactions(starter.load_data, end):
        _, _, _, truth, _, _ = starter.load_data(source, cutoff, horizon)
    return truth, end


def history_lengths(past, events, users):
    return {uid: len(set(past.history.get(uid, ())) |
                    {isin for _, isin, kind in events.get(uid, ()) if kind in ("Buy", "Sell")})
            for uid in users}


def ranking(past, events, users, cutoff, config):
    assets = sorted(past.assets)
    cols = {isin: i for i, isin in enumerate(assets)}
    train_users = sorted(set(events) | set(past.history))
    rows = {uid: i for i, uid in enumerate(train_users)}
    binary = matrix([past.history.get(uid, {}) for uid in train_users], cols)
    binary.data.fill(1)
    data = SimpleNamespace(users=users, assets=assets, asset_index=cols, history=past.history,
                           latest_buy=past.last_buy, cutoff=date.fromisoformat(cutoff),
                           binary_buy=binary, user_rows=np.array([rows[uid] for uid in users]))
    buy = repeat_pop.fit(data, config)
    graph = ppr.fit(data, config["base"])
    ranks = {}
    for uid, own, neighbors in zip(users, buy(), graph(), strict=True):
        prefix = own[:config["cap"]]
        seen = set(own)
        tail = list(islice((i for i in neighbors if i not in seen), 20 - len(prefix)))
        if len(prefix) + len(tail) != 20:
            raise ValueError(f"{cutoff}: insufficient unique PPR candidates for {uid}")
        ranks[uid] = [(assets[i], "own") for i in prefix] + [(assets[i], "ppr") for i in tail]
    return ranks


def save_control(window, users, ranks):
    source = FINAL / "outputs" / window / METHOD / "predictions.csv"
    header, *rows = source.read_bytes().splitlines(keepends=True)
    chosen = {uid.encode() for uid in users}
    expected = header + b"".join(row for row in rows if row.split(b",", 2)[1] in chosen)
    newline = b"\r\n" if header.endswith(b"\r\n") else b"\n"
    actual = header + b"".join(
        f"{METHOD},{uid},{n},{isin}".encode() + newline
        for uid in users for n, (isin, _) in enumerate(ranks[uid][:10], 1))
    if actual != expected:
        raise ValueError(f"{window}: matched control is not byte-identical to the frozen rows")
    path = POOL_DIR / f"{window}_matched_top10.csv"
    path.write_bytes(actual)
    return sha256(path)


def payloads(past, ranks, users, cutoff, prefix):
    features = {isin: pools.starter.tokens(row) for isin, row in past.assets.items()}
    for n, uid in enumerate(users, 1):
        ranked = [isin for isin, _ in ranks[uid]]
        payload = common_payload(f"{prefix}{n:04d}", cutoff, past.assets, past.profiles[uid],
                                 past.history[uid], past.last_buy[uid], ranked)
        cbf = pools.starter.order(pools.starter.content_scores(past.history[uid], features))[:50]
        cbf_rank = {isin: rank for rank, isin in enumerate(cbf, 1)}
        for candidate, isin in zip(payload["candidates"], ranked, strict=True):
            candidate["source_cbf_rank"] = cbf_rank.get(isin)
        yield payload


def prepare_pools(source, starter, protocol, config):
    POOL_DIR.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    summary = {}
    # This is an already published aggregate without user identities or labels.
    aggregate = read_json(FINAL / "results/stage5_dev_evidence.json")["segments"]["История / 10+"]
    for window, settings in protocol["windows"].items():
        cutoff = settings["cutoff"]
        past, events = snapshot(source, cutoff)
        users, eligible = window_reference(window)
        if set(past.assets) != eligible:
            raise ValueError(f"{window}: eligible universe differs from the frozen protocol")
        lengths = history_lengths(past, events, users)
        selected = [uid for uid in users if lengths[uid] >= 10]
        ranks = ranking(past, events, selected, cutoff, config)
        path = POOL_DIR / f"{window}.csv"
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("user_id", "rank", "ISIN", "source"))
            for uid in selected:
                writer.writerows((uid, rank, isin, kind) for rank, (isin, kind) in enumerate(ranks[uid], 1))
        counts = {"users": len(selected), "pool_sha256": sha256(path),
                  "matched_sha256": save_control(window, selected, ranks), "matched_users": len(selected)}
        if window == "val":
            truth, end = labels(starter, source, cutoff, settings["horizon_days"])
            if end != settings["end_exclusive"]:
                raise ValueError("VAL label boundary differs")
            metrics = []
            for uid in selected:
                relevant = truth.get(uid, set())
                hits = sorted({isin for isin, _ in ranks[uid]} & relevant)
                metrics.append({"relevant_count": len(relevant), "ndcg_at_10": starter.ndcg10(hits, relevant)})
            oracle = starter.aggregate(metrics)
            counts.update(nonempty=oracle["nonempty_truth_users"], oracle_all=oracle["ndcg_at_10"],
                          oracle_nonempty=oracle["ndcg_at_10_nonempty"])
        else:
            if len(selected) != aggregate["users"]:
                raise ValueError("DEV 10+ cohort size differs from the published segment aggregate")
            counts.update(nonempty=aggregate["nonempty"], count_source="published 10+ aggregate only")
        write_json(WORK / f"{window}_inputs.json", {
            "users": selected, "payloads": list(payloads(past, ranks, selected, cutoff, window.upper())),
            "lengths": {uid: lengths[uid] for uid in selected},
        })
        summary[window] = counts
        print(window, counts, flush=True)
    write_json(POOL_DIR / "manifest.json", summary)


def supervise(users, ranks, rows, truth):
    groups, maps = [], []
    for uid, payload in zip(users, rows, strict=True):
        relevant = truth.get(uid, set())
        ids = [isin for isin, _ in ranks[uid]]
        key = payload["user_alias"]
        groups.append({"group_key": key, "full_truth_count": len(relevant),
                       "candidate_aliases": [r["asset_alias"] for r in payload["candidates"]],
                       "labels": [int(isin in relevant) for isin in ids]})
        maps.append({"group_key": key, "pool_isins": ids})
    return groups, maps


def fit(source, starter, config, protocol):
    import lightgbm
    from train_stage2 import build_features, train_grid

    train_rows, train_groups, slices = [], [], {}
    for cutoff in TRAIN_CUTS:
        past, events = snapshot(source, cutoff)
        warm = pools.starter.select_users(past.profiles, past.history, "warm", 0, None)
        eligible = history_lengths(past, events, warm)
        users = [uid for uid in warm if eligible[uid] >= 10]
        ranks = ranking(past, events, users, cutoff, config)
        rows = list(payloads(past, ranks, users, cutoff, cutoff + ":"))
        truth, end = labels(starter, source, cutoff, 60)
        groups, _ = supervise(users, ranks, rows, truth)
        train_rows.extend(rows)
        train_groups.extend(groups)
        slices[cutoff] = {"end_exclusive": end, "users": len(users),
                          "nonempty": sum(bool(truth.get(uid)) for uid in users),
                          "groups_with_candidate_hit": sum(any(g["labels"]) for g in groups)}
        print(cutoff, slices[cutoff], flush=True)
    val = read_json(WORK / "val_inputs.json")
    val_pool = {uid: [] for uid in val["users"]}
    with (POOL_DIR / "val.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            val_pool[row["user_id"]].append((row["ISIN"], row["source"]))
    val_settings = protocol["windows"]["val"]
    truth, _ = labels(starter, source, val_settings["cutoff"], val_settings["horizon_days"])
    valid_groups, valid_maps = supervise(val["users"], val_pool, val["payloads"], truth)
    out = ROOT / "lambdamart"
    out.mkdir(exist_ok=True)
    scratch = WORK / "features"
    scratch.mkdir(exist_ok=True)
    lm = read_json(HW8 / "LAMBDAMART_CONFIG.json")
    if lightgbm.__version__ != lm["lightgbm_version"]:
        raise ValueError("Use the frozen HW9 LightGBM version")
    text = read_json(HW8 / "TEMPORAL_CONFIG.json")["text_settings"]
    matrices, features = build_features(scratch, {"train": train_rows, "validation": val["payloads"]}, text)
    result = train_grid(out, lm, matrices["train"], matrices["validation"], train_groups, valid_groups, valid_maps)
    (out / "train_encoder.joblib").write_bytes((scratch / "train_encoder.joblib").read_bytes())
    write_json(out / "manifest.json", {
        "sources": "HW9 build_features and train_grid", "training_slices": slices, "features": features,
        "training": result, "lightgbm": lightgbm.__version__, "val_pool_sha256": sha256(POOL_DIR / "val.csv"),
        "files_sha256": {name: sha256(out / name) for name in ("model.txt", "train_encoder.joblib")},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("pools", "fit"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--starter", type=Path)
    args = parser.parse_args()
    protocol, starter_path, source = inputs(args.starter, args.data_dir)
    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    config = read_json(FINAL / "results/stage5_val_lock.json")["chosen_caps"][METHOD]
    if config != {"cap": 10, "half_life_days": 45, "base": {"restart": 0.4, "iterations": 6}}:
        raise ValueError("Frozen team parameters differ from PROTOCOL.md")
    with threadpool_limits(limits=1):
        if args.step == "pools":
            prepare_pools(source, starter, protocol, config)
        else:
            fit(source, starter, config, protocol)


if __name__ == "__main__":
    main()
