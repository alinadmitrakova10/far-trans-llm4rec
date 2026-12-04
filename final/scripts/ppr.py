"""Personalized PageRank on the historical bipartite Buy graph."""

import numpy as np
from scipy.sparse import diags

from classical_data import rank_scores


def normalize_rows(matrix):
    total = np.asarray(matrix.sum(axis=1)).ravel()
    inverse = np.divide(1, total, out=np.zeros_like(total), where=total > 0)
    return diags(inverse, format="csr") @ matrix


def fit(data, params):
    graph = data.binary_buy
    user_to_item = normalize_rows(graph)
    item_to_user = normalize_rows(graph.T)
    two_steps = (item_to_user @ user_to_item).toarray()
    restart = np.float32(params["restart"])
    continuation = np.float32(1 - restart)

    def recommend():
        def batches():
            for start in range(0, len(data.user_rows), 256):
                rows = data.user_rows[start:start + 256]
                one_step = continuation * user_to_item[rows].toarray()
                injection = restart * one_step
                iterations = params["iterations"]
                # Eliminate the intermediate user state from the bipartite walk.
                # Item mass at t=0 is zero, at t=1 it is one_step, and
                # a[t+2] = injection + (1-restart)^2 * a[t] @ two_steps.
                scores = one_step if iterations % 2 else np.zeros_like(one_step)
                for _ in range(iterations // 2):
                    scores = injection + (continuation * continuation) * (scores @ two_steps)
                yield from rank_scores(scores)
        return batches()

    return recommend
