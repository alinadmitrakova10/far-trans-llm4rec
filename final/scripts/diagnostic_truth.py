"""Classify relevant pairs using eligible pre-cutoff activity."""

from collections import Counter


def histories(data):
    buy, sell, latest = {}, {}, {}
    for uid in data.users:
        buy[uid] = set(data.history[uid])
        sell[uid] = set()
        dates = {}
        for day, isin, kind in data.events[uid]:
            if kind not in ("Buy", "Sell"):
                raise ValueError(f"Unexpected transaction type: {kind}")
            if kind == "Sell":
                sell[uid].add(isin)
            dates[isin] = max(day, dates.get(isin, day))
        latest[uid] = sorted(dates, key=lambda isin: (-int(dates[isin].replace("-", "")), isin))
        if set(latest[uid]) != buy[uid] | sell[uid]:
            raise ValueError("Own history differs from pre-cutoff Buy and Sell events")
    return buy, sell, latest


def partition_truth(users, truth, buy, sell):
    pairs, groups = Counter(), Counter()
    per_user = {}
    for uid in users:
        relevant = truth.get(uid, set())
        repeats = relevant & buy[uid]
        sell_only = (relevant - buy[uid]) & sell[uid]
        unseen = relevant - buy[uid] - sell[uid]
        per_user[uid] = {"repeat": repeats, "sell_only": sell_only, "unseen": unseen}
        for kind, items in per_user[uid].items():
            pairs[kind] += len(items)
        if relevant:
            if repeats and (sell_only or unseen):
                groups["mixed"] += 1
            else:
                groups["repeat_only" if repeats else "new_only"] += 1
    return per_user, dict(pairs), dict(groups)
