"""Team adapters for the vendored HW9 candidate generators."""

from time import perf_counter
import sys

from validate_predictions import PROJECT


VENDOR = PROJECT / "vendor/hw9"
sys.path[:0] = [
    str(VENDOR / "daria/hw9_ranker"),
    str(VENDOR / "alina/hw9"),
]

from pools import Slice, build_pool, candidate_sources, load_slice
from stage6_prepare import build_hybrid, read_pool
import run as alina


DARIA_REF = "9acdbf1175b7d3cd322ce745a4f23f3ea6b79a8f"
ALINA_REF = "0ff7f8ba8a0ffff174eebbe67f2c638ee14f6861"
TOKENIZER_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"


def u1(snapshot, users):
    return {
        uid: [isin for isin, _ in build_pool("U1", sources, snapshot.assets)]
        for uid, sources, _ in candidate_sources(snapshot, users)
    }


def tokenizer(path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(path), padding_side="left",
                                         trust_remote_code=False, local_files_only=True)


def fit_tfidf(users, assets, profiles, history, events, cutoff, tok):
    started = perf_counter()
    neighbors = sorted(uid for uid in profiles if history.get(uid))
    if not set(users) <= set(neighbors):
        raise ValueError("Evaluation users must belong to the warm pre-cutoff neighbor corpus")
    full = alina.build_profiles(neighbors, assets, history, events, cutoff)
    profiles, _ = alina.shared_token_limit(full, tok)
    documents = [alina.serialize(profiles[uid]) for uid in neighbors]
    dense = alina.TfidfVectorizer(**alina.TFIDF).fit_transform(documents).toarray()
    return dense, neighbors, perf_counter() - started


def tfidf_rank(dense, neighbors, users, history, assets, pop_scores, *, raw_hw9=False):
    if raw_hw9:
        ranks, _ = alina.recommend(dense, neighbors, users, history, assets, pop_scores)
    else:
        ranks, _ = alina.recommend(dense, neighbors, users, history, assets, pop_scores,
                                   candidate_limit=20, positive_only=True)
    return ranks


def d2(ranks, users, popularity):
    return {uid: [isin for isin, _ in build_hybrid(ranks.get(uid, ()), popularity)] for uid in users}
