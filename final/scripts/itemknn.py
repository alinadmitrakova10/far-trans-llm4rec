"""Count-weighted item cosine neighbors on pre-cutoff Buy or Buy+Sell events."""

import numpy as np

from classical_data import rank_scores


def fit(data, params):
    interactions = data.buy if params["events"] == "buy" else data.buy_sell
    dot = (interactions.T @ interactions).toarray()
    norm = np.sqrt(np.diag(dot))
    divisor = np.outer(norm, norm)
    similarity = np.divide(dot, divisor, out=np.zeros_like(dot), where=divisor > 0)
    np.fill_diagonal(similarity, 0)
    neighbors = np.argsort(-similarity, axis=1, kind="stable")[:, :params["k"]]
    kept = np.zeros_like(similarity)
    rows = np.arange(len(norm))[:, None]
    kept[rows, neighbors] = similarity[rows, neighbors]

    def recommend():
        return rank_scores(interactions[data.user_rows] @ kept)

    return recommend
