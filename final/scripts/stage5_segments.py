"""Measure the v2 segments with the same oracle and frozen repeat methods."""

from diagnostic_pools import deterministic_order
from diagnostic_positions import rankings
from diagnostic_segments import ORACLE, UNKNOWN, membership, saved_scores
from diagnostic_truth import histories, partition_truth


DIMENSIONS = ("История", "Риск-профиль")
METHODS = ("repeat_pop", "repeat_ppr", ORACLE)


def stages(window, data, truth, source_dir, base_params):
    buy, sell, own = histories(data)
    partitions, _, _ = partition_truth(data.users, truth, buy, sell)
    popularity = [data.assets[ix] for ix in data.popularity]
    ppr_saved = rankings(window, "ppr", data.users)
    orders = deterministic_order("ppr", data, base_params, popularity)
    oracle = {}
    for uid, order in zip(data.users, orders, strict=True):
        if order[:10] != ppr_saved[uid]:
            raise ValueError(f"{window}: PPR differs from the frozen ranking")
        pool = list(dict.fromkeys(own[uid] + order))[:20]
        relevant = truth.get(uid, set())
        oracle[uid] = data.starter.ndcg10(sorted(set(pool) & relevant), relevant)

    scores = {method: saved_scores(window, method, data.users, truth) for method in METHODS[:-1]}
    scores[ORACLE] = oracle
    groups = membership(data, source_dir, own)
    result = {}
    for dimension in DIMENSIONS:
        for label, users in groups.get(dimension, {}).items():
            if dimension == "Риск-профиль" and label == UNKNOWN:
                continue
            total = sum(len(truth.get(uid, ())) for uid in users)
            new = sum(len(partitions[uid]["sell_only"]) + len(partitions[uid]["unseen"]) for uid in users)
            row = {
                "dimension": dimension, "label": label, "users": len(users),
                "nonempty": sum(bool(truth.get(uid)) for uid in users),
                "new_share": new / total if total else None,
            }
            for method, user_scores in scores.items():
                records = [{"ndcg_at_10": user_scores[uid], "relevant_count": len(truth.get(uid, ()))}
                           for uid in users]
                row[method] = data.starter.aggregate(records)["ndcg_at_10"]
            row["gap"] = row[ORACLE] - row["repeat_pop"] if users else None
            result[f"{dimension} / {label}"] = row
    return result


def select_v2(segments, threshold):
    allowed = {name: row for name, row in segments.items() if row["nonempty"] >= threshold}
    winner = min(allowed, key=lambda name: (-allowed[name]["gap"], -allowed[name]["users"], name))
    return allowed, winner
