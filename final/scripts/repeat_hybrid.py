"""Reserve a fixed prefix for repeats, then use a tuned base recommender."""

from itertools import chain

import repeat_pop


def fit_hybrid(base_fit, data, params):
    repeats = repeat_pop.fit(data, params)
    base = base_fit(data, params["base"])
    slots = params["repeat_slots"]

    def recommend():
        for own, candidates in zip(repeats(), base(), strict=True):
            yield chain(own[:slots], candidates)

    return recommend
