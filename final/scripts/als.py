"""Confidence-weighted CPU implicit ALS on historical Buy counts."""

from implicit.cpu.als import AlternatingLeastSquares
import numpy as np

from classical_data import rank_scores


def fit(data, params, seed):
    confidence = data.buy.copy()
    confidence.data *= params["alpha"]
    confidence.data += 1
    model = AlternatingLeastSquares(
        factors=params["factors"], regularization=params["regularization"],
        iterations=params["iterations"], num_threads=1, random_state=seed,
    )
    model.fit(confidence, show_progress=False)
    unseen = np.asarray(data.buy.getnnz(axis=0) == 0)

    def recommend():
        scores = model.user_factors[data.user_rows] @ model.item_factors.T
        scores[:, unseen] = -np.inf
        return rank_scores(scores, positive_only=False)

    return recommend
