"""Evaluate pinned HW9 initial rankings under the frozen final protocol."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from classical_data import load_window
from diagnostic_pools import deterministic_order
from diagnostic_positions import rankings
from diagnostic_truth import histories
from hw9_builders import Slice, d2, fit_tfidf, tfidf_rank, tokenizer, u1
from hw9_repro import DEFAULT_TOKENIZER, EXPECTED
from report_classical import user_scores
from run_classical import BASELINES, VAL_RESULTS, inputs, read_json, save, write_json
from run_stage5 import DEV as STAGE5_DEV, LOCK as STAGE5_VAL, STAGE_GRID, method_order, text_digest
from team_paths import hw2_root
from validate_predictions import PROJECT


NEW_METHODS = ("u1_initial", "tfidf_knn_d2_initial")
VAL_LOCK = PROJECT / "results/hw9_extension_val.json"
DEV_EVIDENCE = PROJECT / "results/hw9_extension_dev.json"
REPRO = PROJECT / "results/HW9_REPRO.json"
REFERENCES = ("repeat_ppr_cap", *NEW_METHODS)


def evaluate(data, truth, pools, fit_seconds, recommend_seconds, params):
    records, rows = [], []
    eligible = set(data.assets)
    for uid in data.users:
        pool = pools[uid]
        if len(pool) != 20 or len(set(pool)) != 20 or not set(pool) <= eligible:
            raise ValueError("Expected exactly 20 distinct eligible ISINs")
        row = pool[:10]
        relevant = truth.get(uid, set())
        rows.append(row)
        records.append({"user_id": uid, "relevant_count": len(relevant),
                        "ndcg_at_10": data.starter.ndcg10(row, relevant)})
    return {"params": params, **data.starter.aggregate(records), "fit_seconds": fit_seconds,
            "recommend_seconds": recommend_seconds}, records, rows


def pool_summary(data, truth, pools, own_buy):
    totals, hits = Counter(), Counter()
    oracles = []
    for uid in data.users:
        relevant = truth.get(uid, set())
        repeat = relevant & own_buy[uid]
        new = relevant - repeat
        included = set(pools[uid]) & relevant
        totals.update({"all": len(relevant), "repeat": len(repeat), "new": len(new)})
        hits.update({"all": len(included), "repeat": len(repeat & included), "new": len(new & included)})
        oracles.append({"relevant_count": len(relevant),
                        "ndcg_at_10": data.starter.ndcg10(sorted(included), relevant)})
    return {**{f"recall_{kind}": hits[kind] / totals[kind] for kind in ("all", "repeat", "new")},
            "oracle_all": data.starter.aggregate(oracles)["ndcg_at_10"],
            "hits": dict(hits), "totals": dict(totals)}


def run_window(window, data, truth, source_dir, tok_path):
    cutoff = data.cutoff.isoformat()
    profiles = data.starter.latest_before(source_dir / "customer_information.csv", "customerID", cutoff)
    snapshot = Slice(data.raw_assets, profiles, data.history, data.latest_buy, None)
    started = perf_counter()
    u1_ranked = u1(snapshot, data.users)
    u1_seconds = perf_counter() - started
    u1_result = evaluate(data, truth, u1_ranked, 0.0, u1_seconds, {"pool": "HW9 U1", "depth": 20})
    print(f"{window} U1: {u1_result[0]['ndcg_at_10']:.9f}", flush=True)

    tok = tokenizer(tok_path)
    dense, neighbors, fit = fit_tfidf(data.users, data.raw_assets, profiles, data.history, data.events, cutoff, tok)
    pop_scores = data.starter.popularity_scores(data.history, data.raw_assets)
    started = perf_counter()
    prefix = tfidf_rank(dense, neighbors, data.users, data.history, data.raw_assets, pop_scores)
    tfidf_ranked = d2(prefix, data.users, data.starter.order(pop_scores))
    tfidf_seconds = perf_counter() - started
    del dense
    tfidf_result = evaluate(data, truth, tfidf_ranked, fit, tfidf_seconds,
                            {"neighbors": 20, "profile_tokens": 512, "depth": 20, "fill": "HW9 D2"})
    print(f"{window} TF-IDF + D2: {tfidf_result[0]['ndcg_at_10']:.9f}", flush=True)
    methods = dict(zip(NEW_METHODS, (u1_result, tfidf_result), strict=True))
    for method, result in methods.items():
        save(window, method, data, result)

    frozen_ppr = read_json(VAL_RESULTS)["selected"]["ppr"]
    own_buy, _, own = histories(data)
    popularity = [data.assets[ix] for ix in data.popularity]
    ppr = deterministic_order("ppr", data, frozen_ppr, popularity)
    saved_ppr = rankings(window, "ppr", data.users)
    union = {}
    for uid, row in zip(data.users, ppr, strict=True):
        if row[:10] != saved_ppr[uid]:
            raise ValueError(f"{window}: PPR differs from the frozen output")
        union[uid] = list(dict.fromkeys(own[uid] + row))[:20]
    return {
        "methods": {method: read_json(PROJECT / "outputs" / window / method / "metrics.json") for method in methods},
        "pools": {
            "history_ppr": pool_summary(data, truth, union, own_buy),
            "u1": pool_summary(data, truth, u1_ranked, own_buy),
            "tfidf_d2": pool_summary(data, truth, tfidf_ranked, own_buy),
        },
    }


def dev_comparisons(winner, users, dev_scores, grid):
    def scores(method):
        baseline = method in BASELINES
        out = PROJECT / "outputs/dev" / ("baselines" if baseline else method)
        path = out / "per_user.csv"
        if baseline and not path.exists():
            path = (hw2_root(PROJECT.parent).parent / "project_final/outputs/dev/baselines/per_user.csv")
        values = user_scores(path, users, method if baseline else None)
        if abs(values.mean() - dev_scores[method]["ndcg_at_10"]) > 1e-12:
            raise ValueError(f"{method}: per-user mean differs from the DEV score")
        return values

    chosen = scores(winner)
    draws = np.random.default_rng(grid["seed"]).integers(
        0, len(users), (grid["bootstrap_repeats"], len(users)))
    result = {}
    for method in REFERENCES:
        diff = chosen - scores(method)
        low, high = np.quantile(diff[draws].mean(axis=1), [0.025, 0.975])
        result[method] = {"delta": float(diff.mean()), "low": float(low), "high": float(high)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val", "dev"))
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    repro = read_json(REPRO)
    if not repro["passed"] or repro["protocol_hash"] != EXPECTED:
        raise ValueError("HW9 reproduction must pass before running VAL or DEV")
    if args.window == "dev":
        locked = read_json(VAL_LOCK)
        if locked["prior_lock_sha256"] != text_digest(STAGE5_VAL):
            raise ValueError("The staged decision no longer matches stage five")
    protocol, starter, source_dir = inputs(args.starter, args.data_dir)
    grid = read_json(STAGE_GRID)
    with threadpool_limits(limits=1):
        data, truth = load_window(args.window, protocol["windows"][args.window], starter, source_dir)
        result = run_window(args.window, data, truth, source_dir, args.tokenizer)
    if args.window == "val":
        prior = read_json(STAGE5_VAL)
        candidates = {**prior["candidates"], **result["methods"]}
        shortlist = method_order(candidates, grid["method_ndcg_tolerance_exclusive"])
        write_json(VAL_LOCK, {**result, "decision_v1": prior["team_method"], "decision_v2": shortlist[0],
                            "shortlist": shortlist, "prior_lock_sha256": text_digest(STAGE5_VAL)})
        print(f"Decision v2 (VAL): {shortlist[0]}", flush=True)
    else:
        methods = {**read_json(STAGE5_DEV)["methods"], **result["methods"]}
        comparisons = dev_comparisons(locked["decision_v2"], data.users, methods, grid)
        write_json(DEV_EVIDENCE, {**result, "pairwise": comparisons, "val_lock_sha256": text_digest(VAL_LOCK)})


if __name__ == "__main__":
    main()
