"""Repeat prefix followed by the VAL-selected personalized PageRank model."""

import ppr
from repeat_hybrid import fit_hybrid


def fit(data, params):
    return fit_hybrid(ppr.fit, data, params)
