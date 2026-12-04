"""A diagnostic table row with the hybrid's fixed repeat-prefix budget."""

from diagnostic_positions import popular_fill


def repeat_cap(data, truth, saved, purchase_history, popularity, slots):
    records, fills = [], 0
    for uid in data.users:
        prefix = saved[uid][:min(slots, len(purchase_history[uid]))]
        if not set(prefix) <= purchase_history[uid]:
            raise ValueError("Saved repeat_pop prefix contains an item outside the Buy history")
        result = popular_fill(prefix, popularity)
        fills += len(result) - len(prefix)
        relevant = truth.get(uid, set())
        records.append({
            "relevant_count": len(relevant),
            "ndcg_at_10": data.starter.ndcg10(result, relevant),
        })
    return {**data.starter.aggregate(records), "popularity_additions": fills}
