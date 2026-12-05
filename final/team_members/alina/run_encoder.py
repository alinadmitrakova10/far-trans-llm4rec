"""Matched FAR-Trans user-history encoder experiment using the team DEV protocol."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits


HERE = Path(__file__).resolve().parent
FINAL = HERE.parents[1]
sys.path.insert(0, str(FINAL / "scripts"))

from classical_data import load_window
from hw9_builders import alina, d2
from profiles import build_profiles, model_input, serialize, shared_token_limit
from qwen import MODEL_ID, REVISION, embed, tokenizer
from scorer import NEIGHBOR_K, recommend
from validate_predictions import HEADER, validate

GRID_PATH = HERE / "grid.json"
PROTOCOL_PATH = FINAL / "DEV_PROTOCOL.json"
METHODS = ("tfidf_knn", "qwen_knn")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def experiment_identity():
    paths = (GRID_PATH, PROTOCOL_PATH, Path(__file__), Path(sys.modules["scorer"].__file__),
             Path(sys.modules["qwen"].__file__), Path(sys.modules["profiles"].__file__),
             Path(alina.__file__))
    return {p.relative_to(FINAL).as_posix(): digest(p) for p in paths}


def candidate_recall(pools, history, truth):
    totals, hits = Counter(), Counter()
    for uid, pool in pools.items():
        relevant = truth.get(uid, set())
        history_items = history.get(uid, {})
        repeat = relevant.intersection(history_items)
        new = relevant - repeat
        included = set(pool)
        for name, items in (("all", relevant), ("repeat", repeat), ("new", new)):
            totals[name] += len(items)
            hits[name] += len(items & included)
    return {
        group: {"hits": hits[group], "total": totals[group],
                "recall": hits[group] / totals[group] if totals[group] else None}
        for group in ("all", "repeat", "new")
    }


def paired_intervals(records, grid):
    a, b = (records[method] for method in METHODS)
    if any((x["user_id"], x["relevant_count"]) != (y["user_id"], y["relevant_count"])
           for x, y in zip(a, b, strict=True)):
        raise ValueError("Paired bootstrap requires the same users and truth counts in both methods")
    diff = np.asarray([y["ndcg_at_10"] - x["ndcg_at_10"] for x, y in zip(a, b, strict=True)])
    nonempty = np.asarray([item["relevant_count"] > 0 for item in a])
    rng = np.random.default_rng(grid["bootstrap_seed"])
    indices = rng.integers(0, len(diff), (grid["bootstrap_repeats"], len(diff)))
    samples = diff[indices]
    bought = nonempty[indices]
    counts = bought.sum(axis=1)
    all_ci = np.quantile(samples.mean(axis=1), [0.025, 0.975])
    buyers_ci = np.quantile((samples * bought).sum(axis=1)[counts > 0] / counts[counts > 0],
                            [0.025, 0.975])
    return {
        "contrast": "qwen_knn minus tfidf_knn",
        "n_bootstrap": grid["bootstrap_repeats"],
        "seed": grid["bootstrap_seed"],
        "all": {"delta": float(diff.mean()), "ci95": all_ci.tolist()},
        "nonempty": {"delta": float(diff[nonempty].mean()), "ci95": buyers_ci.tolist()},
    }


def local_inputs(config, starter, data_dir):
    if digest(starter) != config["starter"]["sha256"]:
        raise ValueError("Incorrect starter SHA-256")
    for name, expected in config["source_csv_sha256"].items():
        if digest(data_dir / name) != expected:
            raise ValueError(f"Incorrect SHA-256 for {name}")


def fixed_grid():
    settings = read_json(GRID_PATH)
    if settings["neighbor_k_values"] != [NEIGHBOR_K] or settings["candidate_depth"] != 20:
        raise ValueError("This experiment reuses the k=20 scorer and D2 at depth 20")
    return settings


def prepare(data_dir, starter, config, window, tok):
    from types import SimpleNamespace
    import runpy

    start = perf_counter()
    if window == "june":
        st = SimpleNamespace(**runpy.run_path(str(starter)))
        cutoff = "2021-06-01"
        assets, customers, history, truth, end, _ = st.load_data(data_dir, cutoff, 30)
        users = st.select_users(customers, history, "warm", 100, None)
        if (end != "2021-07-01" or len(assets) != 767 or len(users) != 100
                or sum(bool(truth.get(uid)) for uid in users) != 11):
            raise ValueError("June HW9 protocol does not reproduce")
        events = st.scan_recent_events(data_dir, cutoff, assets)
    else:
        spec = config["windows"][window]
        data, truth = load_window(window, spec, starter, data_dir)
        st, users, assets, history, events = data.starter, data.users, data.raw_assets, data.history, data.events
        cutoff = spec["cutoff"]
        customers = st.latest_before(data_dir / "customer_information.csv", "customerID", cutoff)
    neighbors = sorted(uid for uid in customers if history.get(uid))
    if not set(users) <= set(neighbors):
        raise ValueError("Evaluation users must be in the warm pre-cutoff corpus")
    profiles, _ = shared_token_limit(build_profiles(neighbors, assets, history, events, cutoff), tok)
    popularity = st.popularity_scores(history, assets)
    return SimpleNamespace(starter=st, users=users, truth=truth, assets=assets,
                           history=history, neighbors=neighbors, profiles=profiles, cutoff=cutoff,
                           popularity=popularity, ordered_popularity=st.order(popularity),
                           prepare_seconds=perf_counter() - start)


def fit_tfidf(data):
    started = perf_counter()
    docs = [serialize(data.profiles[uid]) for uid in data.neighbors]
    vectors = alina.TfidfVectorizer(**alina.TFIDF).fit_transform(docs).toarray()
    return vectors, {"fit_seconds": perf_counter() - started, "embedding_seconds": None,
                     "dimensions": vectors.shape[1], "device": "cpu"}


def fit_qwen(data, tok, args):
    started = perf_counter()
    if args.june_archive:
        archive = args.june_archive
        metadata = read_json(archive / "qwen_knn" / "inference.json")
        if (metadata["model_id"], metadata["revision"]) != (MODEL_ID, REVISION):
            raise ValueError("June archive uses a different Qwen model or revision")
        if (read_json(archive / "neighbor_users.json") != data.neighbors
                or read_json(archive / "profiles.json") != data.profiles):
            raise ValueError("June Qwen vectors do not match the rebuilt profiles and user order")
        vectors = np.load(archive / "qwen_knn" / "vectors.npy", allow_pickle=False)
        mode = "saved June vectors"
        embedding_seconds = None
    else:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        print(f"Embedding {len(data.neighbors)} user profiles at cutoff {data.cutoff}", flush=True)
        texts = [model_input(data.profiles[uid]) for uid in data.neighbors]
        vectors, metadata = embed(texts, tok, batch_size=8, device=args.device)
        mode = "fresh inference"
        embedding_seconds = metadata["inference_seconds"]
    if vectors.shape != (len(data.neighbors), 1024) or not np.any(np.isfinite(vectors) & (vectors != 0)):
        raise ValueError("Qwen embeddings are missing or have the wrong shape")
    details = {key: value for key, value in metadata.items() if key != "failures"}
    details["failed_profiles"] = len(metadata.get("failures", ()))
    return vectors, {
        "fit_seconds": perf_counter() - started, "embedding_seconds": embedding_seconds,
        "mode": mode, "device": metadata["device"], "metadata": details,
    }


def run_method(vectors, data, grid, use_d2):
    started = perf_counter()
    options = {"candidate_limit": grid["candidate_depth"], "positive_only": True} if use_d2 else {}
    raw, diagnostics = recommend(vectors, data.neighbors, data.users, data.history,
                                 data.assets, data.popularity, **options)
    # Route scorer fallback through the shared D2 fill, which gives the same
    # popularity order and keeps the pure neighbor prefix distinct for recall.
    if use_d2:
        raw = {uid: row if not diagnostics["users"][uid]["fallback"] else [] for uid, row in raw.items()}
        pools = d2(raw, data.users, data.ordered_popularity)
    else:
        pools = raw
    rec_time = perf_counter() - started
    records = []
    for uid, pool in pools.items():
        expected_length = grid["candidate_depth"] if use_d2 else 10
        if len(pool) != expected_length or len(set(pool)) != len(pool) or not data.assets.keys() >= set(pool):
            raise ValueError("The scorer returned an incomplete or invalid pool")
        relevant = data.truth.get(uid, set())
        records.append({"user_id": uid, "relevant_count": len(relevant),
                        "ndcg_at_10": data.starter.ndcg10(pool, relevant)})
    summary = {**data.starter.aggregate(records), "recommend_seconds": rec_time,
               "fallback_users": sum(row["fallback"] for row in diagnostics["users"].values()),
               "invalid_embeddings": diagnostics["invalid_embedding_rows"]}
    if use_d2:
        summary["recall_at_20"] = candidate_recall(pools, data.history, data.truth)
        summary["recall_at_20_before_d2"] = candidate_recall(raw, data.history, data.truth)
        summary["d2_added_positions"] = sum(len(pools[uid]) - len(raw[uid]) for uid in data.users)
    return pools, records, summary


def output_method(dir_path, method, data, pools, records):
    dest = dir_path / method
    dest.mkdir()
    predictions = dest / "predictions.csv"
    with predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for uid in data.users:
            writer.writerows((method, uid, rank, isin)
                             for rank, isin in enumerate(pools[uid][:10], 1))
    with (dest / "per_user.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("user_id", "relevant_count", "ndcg_at_10"))
        writer.writeheader()
        writer.writerows(records)
    return validate(predictions, data.users, set(data.assets), method)


def check_predecessor(output, stage, identity):
    if stage in ("val", "dev"):
        check = read_json(output / "june" / "summary.json")
        if check.get("june_gate") != "passed" or check["identity"] != identity:
            raise ValueError("Pass the June HW9 reproduction before VAL")
    if stage == "dev":
        lock = read_json(output / "val" / "summary.json")
        if lock["identity"] != identity or lock.get("val_selected_k") != NEIGHBOR_K:
            raise ValueError("Finish and lock VAL before DEV")


def check_june(grid, methods):
    for name, target in grid["expected_june_ndcg_at_10_all"].items():
        actual = methods[name]["ndcg_at_10"]
        if abs(actual - target) > grid["june_absolute_tolerance"]:
            raise ValueError(f"HW9 gate: {name} scored {actual:.10f}, expected {target:.10f}")


def run_stage(args, grid, config, identity, directory):
    stage = "val" if args.stage == "val-tfidf-smoke" else args.stage
    if args.tokenizer_dir:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir), padding_side="left",
                                            trust_remote_code=False, local_files_only=True)
    else:
        tok = tokenizer()
    data = prepare(args.data_dir, args.starter, config, stage, tok)
    result = {"stage": args.stage, "cutoff": data.cutoff, "identity": identity,
              "n_neighbors": len(data.neighbors), "eligible_assets": len(data.assets),
              "shared_preparation_seconds": data.prepare_seconds, "methods": {}}
    records = {}

    def evaluate(method, vectors, fit):
        pools, per_user, stats = run_method(vectors, data, grid, use_d2=(stage != "june"))
        stats.update(fit)
        stats["validation"] = output_method(directory, method, data, pools, per_user)
        result["methods"][method] = stats
        records[method] = per_user
        print(f"{method}: {stats['ndcg_at_10']:.9f} all; {stats['ndcg_at_10_nonempty']:.9f} buyers",
              flush=True)

    tfidf, fit = fit_tfidf(data)
    evaluate("tfidf_knn", tfidf, fit)
    del tfidf
    if args.stage != "val-tfidf-smoke":
        qwen, fit = fit_qwen(data, tok, args)
        evaluate("qwen_knn", qwen, fit)
    if stage == "june":
        check_june(grid, result["methods"])
        result["june_gate"] = "passed"
    elif args.stage == "val":
        result["val_selected_k"] = NEIGHBOR_K
    elif stage == "dev":
        counts = np.asarray([sum(data.history[uid].values()) for uid in data.neighbors])
        for seed in grid["dev_shuffle_seeds"]:
            donors, _, groups = alina.permutation(qwen, counts, seed)
            evaluate(f"qwen_shuffle_{seed}", qwen[donors],
                     {"fit_seconds": 0.0, "embedding_seconds": 0.0, "seed": seed, "groups": groups})
        result["paired_bootstrap"] = paired_intervals(records, grid)
        result["mean_shuffled_ndcg_at_10"] = float(np.mean([
            result["methods"][f"qwen_shuffle_{seed}"]["ndcg_at_10"]
            for seed in grid["dev_shuffle_seeds"]]))
    write_json(directory / "summary.json", result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("june", "val", "dev", "val-tfidf-smoke"))
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--starter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--tokenizer-dir", type=Path)
    parser.add_argument("--june-archive", type=Path, help="Verified historical vectors, June gate only")
    args = parser.parse_args()
    if args.june_archive and args.stage != "june":
        parser.error("--june-archive is available only for June")
    config, grid, identity = read_json(PROTOCOL_PATH), fixed_grid(), experiment_identity()
    local_inputs(config, args.starter, args.data_dir)
    output = args.output_dir.resolve()
    check_predecessor(output, args.stage, identity)
    output.mkdir(parents=True, exist_ok=True)
    target = output / args.stage
    if target.exists():
        raise FileExistsError(f"Will not overwrite a completed stage: {target}")
    with TemporaryDirectory(prefix=f".{args.stage}-", dir=output) as pending, threadpool_limits(limits=1):
        directory = Path(pending)
        run_stage(args, grid, config, identity, directory)
        directory.rename(target)
    print(target / "summary.json", flush=True)


if __name__ == "__main__":
    main()
