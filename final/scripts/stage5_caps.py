"""Score frozen repeat and PPR rankings under an explicit Buy repeat cap."""

from itertools import islice, repeat
from time import perf_counter

import ppr
import repeat_pop


CAP_METHODS = ("repeat_ppr_cap", "repeat_pop_cap")


def fit_rankings(method, params, data):
    repeat_candidates = repeat_pop.fit(data, params)
    base_recommend = ppr.fit(data, params["base"]) if method == "repeat_ppr_cap" else None
    return repeat_candidates, base_recommend


def recommend_rankings(data, cap, repeat_candidates, base_recommend):
    candidates = base_recommend() if base_recommend else repeat(())
    rankings, additions = [], []
    for own, base in zip(repeat_candidates(), candidates):
        seen = set(own)
        prefix = own[:cap]
        remaining = 10 - len(prefix)
        # The PPR score order contains unique column indices.
        selected = list(islice((isin for isin in base if isin not in seen), remaining))
        seen.update(selected)
        needed = remaining - len(selected)
        fills = list(islice((isin for isin in data.popularity if isin not in seen), needed))
        if len(fills) != needed:
            raise ValueError("Insufficient eligible ISINs under the repeat cap")
        additions.append(len(fills))
        rankings.append([data.assets[ix] for ix in prefix + selected + fills])
    if len(rankings) != len(data.users):
        raise ValueError("Recommendation coverage differs from the input users")
    return rankings, additions


def evaluate(method, params, data, truth):
    cap = params["cap"]
    start = perf_counter()
    fitted = fit_rankings(method, params, data)
    fit_seconds = perf_counter() - start

    start = perf_counter()
    rankings, additions = recommend_rankings(data, cap, *fitted)
    recommend_seconds = perf_counter() - start

    records = []
    for uid, ranked in zip(data.users, rankings, strict=True):
        relevant = truth.get(uid, set())
        if sum(isin in data.history[uid] for isin in ranked) > cap:
            raise ValueError(f"{method}: repeat cap exceeded")
        records.append({
            "user_id": uid, "relevant_count": len(relevant),
            "ndcg_at_10": data.starter.ndcg10(ranked, relevant),
        })
    result = {
        "params": params, **data.starter.aggregate(records),
        "fit_seconds": fit_seconds, "recommend_seconds": recommend_seconds,
        "popularity_additions": sum(additions),
    }
    print(f"{method} cap={cap} all={result['ndcg_at_10']:.9f} "
          f"fit={fit_seconds:.4f}s recommend={recommend_seconds:.4f}s", flush=True)
    return result, records, rankings
