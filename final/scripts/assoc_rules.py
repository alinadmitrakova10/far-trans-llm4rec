"""Sum co-purchase rule scores over distinct assets in the user's Buy history."""

import numpy as np

from classical_data import rank_scores


def fit(data, params):
    binary = data.binary_buy
    cooccurrence = (binary.T @ binary).toarray()
    buyers = np.diag(cooccurrence).copy()
    np.fill_diagonal(cooccurrence, 0)
    confidence = np.divide(cooccurrence, buyers[:, None], out=np.zeros_like(cooccurrence),
                           where=buyers[:, None] > 0)
    # Lift is confidence divided by the consequent's marginal purchase probability.
    # The population consists of users with at least one historical eligible Buy.
    buyer_population = np.count_nonzero(np.diff(binary.indptr))
    marginal = buyers / buyer_population
    lift = np.divide(confidence, marginal, out=np.zeros_like(confidence), where=marginal > 0)
    weight = params["lift_weight"]
    rules = confidence * (1 - weight + weight * lift)
    rules[cooccurrence < params["min_support"]] = 0

    def recommend():
        return rank_scores(binary[data.user_rows] @ rules)

    return recommend
