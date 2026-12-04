"""Repeat prefix followed by the VAL-selected item cosine model."""

import itemknn
from repeat_hybrid import fit_hybrid


def fit(data, params):
    return fit_hybrid(itemknn.fit, data, params)
