"""Rank historical Buy assets by count times exponential last-Buy decay."""

from datetime import date
from math import exp2


def fit(data, params):
    half_life_days = params["half_life_days"]
    # These recency scores depend only on the pre-cutoff history.
    scores = [
        {
            isin: count * exp2(-(data.cutoff - date.fromisoformat(data.latest_buy[uid][isin])).days
                              / half_life_days)
            for isin, count in data.history[uid].items()
        }
        for uid in data.users
    ]

    def recommend():
        for row in scores:
            yield [data.asset_index[isin] for isin in sorted(row, key=lambda i: (-row[i], i))]

    return recommend
