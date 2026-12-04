"""Shared pre-cutoff inputs for classical FAR-Trans recommenders."""

from collections import Counter
from datetime import date
from itertools import islice
import runpy
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix

from validate_predictions import PROJECT, window_reference


def matrix(histories, assets):
    indices, counts, offsets = [], [], [0]
    for history in histories:
        for isin, count in history.items():
            indices.append(assets[isin])
            counts.append(count)
        offsets.append(len(indices))
    result = csr_matrix((np.asarray(counts, dtype=np.float32), indices, offsets),
                        shape=(len(histories), len(assets)))
    result.sort_indices()
    return result


def load_window(name, settings, starter_path, source_dir):
    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    cutoff = settings["cutoff"]
    assets, _, histories, truth, end, _ = starter.load_data(
        source_dir, cutoff, settings["horizon_days"])
    users, eligible = window_reference(name)
    if (set(assets) != eligible or end != settings["end_exclusive"]
            or not all(histories.get(uid) for uid in users)
            or sum(bool(truth.get(uid)) for uid in users) != settings["nonempty_truth_users"]):
        raise ValueError(f"{name}: starter data differs from frozen window")

    train_assets = {isin: ix for ix, isin in enumerate(sorted(assets))}
    events = starter.scan_recent_events(source_dir, cutoff, assets)
    train_users = sorted(set(histories) | set(events))
    user_index = {uid: ix for ix, uid in enumerate(train_users)}
    buyer_counts = [histories.get(uid, {}) for uid in train_users]
    interaction_counts = [
        Counter(isin for _, isin, kind in events.get(uid, ()) if kind in ("Buy", "Sell"))
        for uid in train_users
    ]
    buy = matrix(buyer_counts, train_assets)
    buy_sell = matrix(interaction_counts, train_assets)
    binary_buy = buy.copy()
    binary_buy.data.fill(1)
    user_rows = np.array([user_index[uid] for uid in users])
    pop = starter.popularity_scores(histories, assets)
    latest_buy = {}
    for uid in users:
        last = {}
        for day, isin, kind in events[uid]:
            if kind == "Buy":
                last[isin] = max(last.get(isin, day), day)
        latest_buy[uid] = last
    return SimpleNamespace(
        users=users, assets=list(train_assets), asset_index=train_assets, user_rows=user_rows,
        buy=buy, buy_sell=buy_sell, binary_buy=binary_buy,
        popularity=[train_assets[isin] for isin in starter.order(pop)],
        history=histories, latest_buy=latest_buy, cutoff=date.fromisoformat(cutoff),
        starter=starter, raw_assets=assets, events=events,
    ), truth


def rank_scores(scores, *, positive_only=True):
    """Asset indices resolve ties by ISIN because columns are sorted by ISIN."""
    order = np.argsort(-scores, axis=1, kind="stable")
    for indices, row in zip(order, scores, strict=True):
        values = row[indices]
        keep = np.isfinite(values)
        if positive_only:
            keep &= values > 0
        yield indices[keep]


def fill_rankings(candidates, popularity, k=10):
    rankings, added = [], 0
    for raw in candidates:
        ranked = list(dict.fromkeys(raw))[:k]
        used = set(ranked)
        extra = list(islice((item for item in popularity if item not in used), k - len(ranked)))
        rankings.append(ranked + extra)
        added += len(extra)
    return rankings, added
