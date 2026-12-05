"""Measure pair recall from complete, explicit Top-20 files."""

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path
import sys

from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[2]
sys.path.insert(0, str(FINAL / "scripts"))

from classical_data import load_window
from diagnostic_pools import deterministic_order
from diagnostic_positions import rankings
from diagnostic_truth import histories
from hw9_builders import Slice, d2, fit_tfidf, tfidf_rank, tokenizer, u1
from run_audit import check_inputs
from run_classical import read_json, sha256, write_json

DEPTH = 20


def save_pool(path, users, items):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(("user_id", "rank", "ISIN"))
        for uid in users:
            writer.writerows((uid, rank, isin) for rank, isin in enumerate(items[uid], 1))


def read_pool(path, eligible):
    rows = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            uid, rank, isin = row["user_id"], int(row["rank"]), row["ISIN"]
            if rank in rows[uid] or isin not in eligible or isin in rows[uid].values():
                raise ValueError(f"{path}: duplicate rank or ISIN, or ineligible asset")
            rows[uid][rank] = isin
    positions = set(range(1, DEPTH + 1))
    if not rows or any(set(slots) != positions for slots in rows.values()):
        raise ValueError(f"{path}: must contain exactly 20 ranked assets per user")
    return {uid: [slots[rank] for rank in range(1, DEPTH + 1)] for uid, slots in rows.items()}


def recall(pools, truth, buy, users):
    """Micro-average hits on distinct user–ISIN pairs, with no ranking generation."""
    if set(pools) != set(users):
        raise ValueError("Pool user set does not equal the specified cohort")
    totals, hits = Counter(), Counter()
    for uid in users:
        relevant = truth.get(uid, set())
        repeat = relevant & buy[uid]
        new = relevant - repeat
        pool = set(pools[uid])
        totals.update({"all": len(relevant), "repeat": len(repeat), "new": len(new)})
        hits.update({"all": len(relevant & pool), "repeat": len(repeat & pool),
                     "new": len(new & pool)})
    return {"users": len(users), "totals": dict(totals), "hits": dict(hits),
            **{f"recall_{key}": hits[key] / total if total else None
               for key, total in totals.items()}}


def audit_window(split, settings, args, tok, output):
    data, truth = load_window(split, settings, args.starter, args.data_dir)
    buy, _, own = histories(data)
    eligible = set(data.assets)
    cap_path = FINAL / "ranker_llm/pools" / f"{split}.csv"
    cap_manifest = read_json(cap_path.parent / "manifest.json")[split]
    if sha256(cap_path) != cap_manifest["pool_sha256"]:
        raise ValueError("Published pool SHA-256 differs from its manifest")
    cap = read_pool(cap_path, eligible)
    cohort = [uid for uid in data.users if len(own[uid]) >= 10]
    team_top10 = rankings(split, "repeat_ppr_cap", data.users)
    if list(cap) != cohort or any(row[:10] != team_top10[uid] for uid, row in cap.items()):
        raise ValueError("Published cap pool cohort or prefix differs from team Top-10")
    assert len(cohort) == cap_manifest["users"]
    saved = {"repeat_ppr_cap10": {**recall(cap, truth, buy, cohort), "sha256": sha256(cap_path)}}

    cutoff = settings["cutoff"]
    profiles = data.starter.latest_before(args.data_dir / "customer_information.csv", "customerID", cutoff)
    snapshot = Slice(data.raw_assets, profiles, data.history, data.latest_buy, None)
    u1_pool = u1(snapshot, data.users)
    pop_scores = data.starter.popularity_scores(data.history, data.raw_assets)
    popularity = data.starter.order(pop_scores)
    dense, neighbors, _ = fit_tfidf(data.users, data.raw_assets, profiles, data.history, data.events, cutoff, tok)
    tfidf = tfidf_rank(dense, neighbors, data.users, data.history, data.raw_assets, pop_scores)
    tfidf_pool = d2(tfidf, data.users, popularity)
    del dense

    params = read_json(FINAL / "results/classical_val_grid.json")["selected"]["ppr"]
    ppr_order = deterministic_order("ppr", data, params, popularity)
    ppr_top10 = rankings(split, "ppr", data.users)
    union = {}
    ppr_changes = 0
    for uid, row in zip(data.users, ppr_order, strict=True):
        ppr_changes += row[:10] != ppr_top10[uid]
        union[uid] = list(dict.fromkeys(own[uid] + row))[:DEPTH]

    original = read_json(FINAL / "results" / f"hw9_extension_{split}.json")["pools"]
    regenerated, matched_subset = {}, dict(saved)
    for name, pool in (("history_ppr", union), ("u1", u1_pool), ("tfidf_d2", tfidf_pool)):
        if name != "history_ppr":
            method = "u1_initial" if name == "u1" else "tfidf_knn_d2_initial"
            top10 = rankings(split, method, data.users)
            changed = sum(pool[uid][:10] != top10[uid] for uid in data.users)
        else:
            changed = ppr_changes
        path = output / f"{split}_{name}.csv"
        save_pool(path, data.users, pool)
        frozen_pool = read_pool(path, eligible)
        row = recall(frozen_pool, truth, buy, data.users)
        reference = original[name]
        if row["totals"] != reference["totals"]:
            raise ValueError(f"{split}/{name}: truth denominators differ")
        regenerated[name] = {
            **row, "sha256": sha256(path), "published_hits": reference["hits"],
            "same_hit_counts": row["hits"] == reference["hits"],
            "changed_top10_users": changed,
        }
        print(split, name, changed, row["hits"], reference["hits"], flush=True)
        matched_subset[name] = recall({uid: frozen_pool[uid] for uid in cohort}, truth, buy, cohort)
    return {"published": saved, "regenerated": regenerated, "matched_10_plus": matched_subset}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    args = parser.parse_args()
    protocol = check_inputs(args.data_dir, args.starter)
    args.output.mkdir(parents=True)
    with threadpool_limits(limits=1):
        tok = tokenizer(args.tokenizer_dir)
        result = {split: audit_window(split, settings, args, tok, args.output)
                  for split, settings in protocol["windows"].items()}
    write_json(args.output / "summary.json", result)


if __name__ == "__main__":
    main()
