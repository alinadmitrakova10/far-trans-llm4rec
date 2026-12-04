"""Measure retrieval depth for the original deterministic generators."""

from importlib import import_module
from itertools import islice

from diagnostic_positions import popular_fill, rankings
from run_classical import read_json
from validate_predictions import PROJECT


DEPTHS = (20, 50)
GENERATORS = ("itemknn", "assoc_rules", "ppr")
POOL_NAMES = ("popularity", "cbf", "itemknn", "assoc_rules", "als", "ppr",
              "history", "history ∪ ppr", "history ∪ als")


def deterministic_order(name, data, params, popularity):
    # These constructors compute fixed count/graph statistics; they optimize no parameters.
    recommend = import_module(name).fit(data, params)
    for row in recommend():
        candidates = [data.assets[ix] for ix in row]
        yield popular_fill(candidates, popularity, len(data.assets))


def cbf_order(data, popularity):
    starter = data.starter
    features = {isin: starter.tokens(asset) for isin, asset in data.raw_assets.items()}
    for uid in data.users:
        scores = starter.content_scores(data.history[uid], features)
        yield starter.order(scores) if any(scores.values()) else popularity


def pool_orders(window, data, own, popularity, selected):
    generators = {
        "popularity": (popularity for _ in data.users),
        "cbf": cbf_order(data, popularity),
        **{name: deterministic_order(name, data, selected[name], popularity) for name in GENERATORS},
    }
    orders = {}
    for name, rows in generators.items():
        baseline = name in ("popularity", "cbf")
        if not baseline:
            path = PROJECT / "outputs" / window / name / "metrics.json"
            if read_json(path)["params"] != selected[name]:
                raise ValueError(f"{name}: saved parameters differ from the VAL selection")
        saved = rankings(window, name, data.users, baseline=baseline)
        orders[name] = {}
        for uid, row in zip(data.users, rows, strict=True):
            if row[:10] != saved[uid]:
                raise ValueError(f"{window}/{name}: deterministic order differs from saved top-ten")
            orders[name][uid] = row
    orders["history"] = own
    orders["history ∪ ppr"] = {
        uid: list(dict.fromkeys(own[uid] + orders["ppr"][uid])) for uid in data.users
    }
    return orders


def pool_metrics(data, truth, partitions, own, orders):
    result, union_at_20 = {}, {}
    repeat_total = sum(len(row["repeat"]) for row in partitions.values())
    new_total = sum(len(row["sell_only"] | row["unseen"]) for row in partitions.values())
    context = {uid: set(own[uid]) for uid in data.users}
    for name in POOL_NAMES:
        result[name] = {}
        for depth in DEPTHS:
            if name not in orders:
                result[name][depth] = None
                continue
            repeat_hits = new_hits = novel_hits = 0
            records = []
            for uid in data.users:
                order = orders[name][uid]
                pool = set(order[:depth])
                relevant = truth.get(uid, set())
                categories = partitions[uid]
                new = categories["sell_only"] | categories["unseen"]
                repeat_hits += len(pool & categories["repeat"])
                new_hits += len(pool & new)
                if new:
                    novel_only = set(islice((isin for isin in order if isin not in context[uid]), depth))
                    novel_hits += len(novel_only & new)
                ideal_hits = sorted(pool & relevant)
                oracle = data.starter.ndcg10(ideal_hits, relevant)
                records.append({"relevant_count": len(relevant), "ndcg_at_10": oracle})
                if name == "history ∪ ppr" and depth == 20:
                    union_at_20[uid] = oracle
            aggregate = data.starter.aggregate(records)
            result[name][depth] = {
                "recall_all": (repeat_hits + new_hits) / (repeat_total + new_total),
                "recall_repeat": repeat_hits / repeat_total,
                "recall_new": new_hits / new_total,
                "recall_new_excluding_history": novel_hits / new_total,
                "oracle_all": aggregate["ndcg_at_10"],
                "oracle_nonempty": aggregate["ndcg_at_10_nonempty"],
            }
    return result, union_at_20
