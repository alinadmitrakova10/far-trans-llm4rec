"""Attribute saved top-ten gains to historical prefixes and popularity fills."""

from collections import Counter
import csv
from itertools import islice
from math import log2

from validate_predictions import HEADER, PROJECT


def rankings(window, method, users, *, baseline=False):
    directory = "baselines" if baseline else method
    path = PROJECT / "outputs" / window / directory / "predictions.csv"
    rows = {uid: {} for uid in users}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != HEADER:
            raise ValueError(f"{path}: invalid header")
        for row in reader:
            if row["method"] == method:
                user_ranks = rows[row["user_id"]]
                rank = int(row["rank"])
                if rank in user_ranks:
                    raise ValueError(f"{path}: duplicate rank")
                user_ranks[rank] = row["ISIN"]
    expected = set(range(1, 11))
    for uid, row in rows.items():
        if set(row) != expected or len(set(row.values())) != 10:
            raise ValueError(f"{path}: invalid top-ten for {uid}")
    return {uid: [row[rank] for rank in range(1, 11)] for uid, row in rows.items()}


def popular_fill(prefix, popularity, size=10):
    used = set(prefix)
    return prefix + list(islice((isin for isin in popularity if isin not in used), size - len(prefix)))


def attribute(users, truth, predictions, prefix_sizes, popularity):
    gain = Counter()
    own_positions = 0
    for uid in users:
        own = prefix_sizes[uid]
        row = predictions[uid]
        if popular_fill(row[:own], popularity) != row:
            raise ValueError("Popularity fill does not reproduce the frozen prediction")
        own_positions += own
        for rank, isin in enumerate(row, 1):
            if isin in truth.get(uid, ()):
                gain["own" if rank <= own else "fill"] += 1 / log2(rank + 1)
    total = gain["own"] + gain["fill"]
    return {
        "own_dcg": gain["own"], "fill_dcg": gain["fill"],
        "own_fraction": gain["own"] / total if total else None,
        "fill_fraction": gain["fill"] / total if total else None,
        "own_positions_mean": own_positions / len(users),
    }
