"""Tune classical recommenders on VAL and evaluate the frozen choices on DEV."""

import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
from time import perf_counter

from threadpoolctl import threadpool_limits

from classical_data import fill_rankings, load_window
from team_paths import hw2_root
from validate_predictions import HEADER, PROJECT, validate


GRID = PROJECT / "CLASSICAL_GRID.json"
VAL_RESULTS = PROJECT / "results/classical_val_grid.json"
HYBRIDS = {"repeat_itemknn": "itemknn", "repeat_ppr": "ppr"}
BASELINES = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inputs(starter_path=None, source_dir=None):
    frozen = read_json(PROJECT / "DEV_PROTOCOL.json")
    hw2 = hw2_root(PROJECT.parent)
    starter_path = starter_path or hw2 / Path(frozen["starter"]["local_hw2_path"]).relative_to("project_group_2module")
    source_dir = source_dir or hw2 / Path(frozen["data_directory"]).relative_to("project_group_2module")
    if sha256(starter_path) != frozen["starter"]["sha256"]:
        raise ValueError("Starter SHA-256 differs from DEV_PROTOCOL.json")
    for name, expected in frozen["source_csv_sha256"].items():
        if sha256(source_dir / name) != expected:
            raise ValueError(f"{name}: SHA-256 differs from DEV_PROTOCOL.json")
    return frozen, starter_path, source_dir


def evaluate(method, params, data, truth, seed):
    fit = importlib.import_module(method).fit
    start = perf_counter()
    recommend = fit(data, params, seed) if method == "als" else fit(data, params)
    fit_seconds = perf_counter() - start

    start = perf_counter()
    indices, additions = fill_rankings(recommend(), data.popularity)
    if len(indices) != len(data.users):
        raise ValueError(f"{method}: wrong number of recommendation lists")
    rankings = [[data.assets[ix] for ix in row] for row in indices]
    recommend_seconds = perf_counter() - start

    records = []
    for uid, ranked in zip(data.users, rankings, strict=True):
        relevant = truth.get(uid, set())
        records.append({
            "user_id": uid, "relevant_count": len(relevant),
            "ndcg_at_10": data.starter.ndcg10(ranked, relevant),
        })
    result = {
        "params": params, **data.starter.aggregate(records),
        "fit_seconds": fit_seconds, "recommend_seconds": recommend_seconds,
        "popularity_additions": additions,
    }
    print(f"{method} {params} all={result['ndcg_at_10']:.9f} "
          f"fit={fit_seconds:.3f}s recommend={recommend_seconds:.3f}s", flush=True)
    return result, records, rankings


def save(window, method, data, evaluated):
    result, records, rankings = evaluated
    out = PROJECT / "outputs" / window / method
    out.mkdir(parents=True, exist_ok=True)
    predictions = out / "predictions.csv"
    with predictions.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(HEADER)
        for uid, row in zip(data.users, rankings, strict=True):
            writer.writerows((method, uid, rank, isin) for rank, isin in enumerate(row, 1))
    status = validate(predictions, data.users, set(data.assets), method)
    with (out / "per_user.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("user_id", "relevant_count", "ndcg_at_10"))
        writer.writeheader()
        writer.writerows(records)
    write_json(out / "metrics.json", {**result, "prediction_validation": status})


def tune(data, truth, grid):
    trials, selected = {}, {}
    for method, variants in grid["methods"].items():
        if not 1 <= len(variants) <= 12:
            raise ValueError(f"{method}: grid size must be 1..12")
        trials[method] = []
        best = None
        for params in variants:
            if method in HYBRIDS:
                params = {**params, "repeat_slots": grid["repeat_slots_in_hybrids"],
                          "base": selected[HYBRIDS[method]]["params"]}
            candidate = evaluate(method, params, data, truth, grid["seed"])
            result = candidate[0]
            trials[method].append(result)
            if best is None or result[grid["selection_metric"]] > best[0][grid["selection_metric"]]:
                best = candidate
        save("val", method, data, best)
        selected[method] = best[0]
    write_json(VAL_RESULTS, {
        "grid_sha256": sha256(GRID), "seed": grid["seed"], "selection_metric": grid["selection_metric"],
        "trials": trials, "selected": {method: row["params"] for method, row in selected.items()},
    })


def evaluate_dev(data, truth, grid):
    val = read_json(VAL_RESULTS)
    if val["grid_sha256"] != sha256(GRID) or val["seed"] != grid["seed"]:
        raise ValueError("VAL choices do not belong to the frozen grid")
    if set(val["selected"]) != set(grid["methods"]):
        raise ValueError("Missing VAL selections")
    for method, params in val["selected"].items():
        candidates = val["trials"][method]
        best = max(candidates, key=lambda row: row[grid["selection_metric"]])
        if params != best["params"] or params != read_json(
                PROJECT / "outputs/val" / method / "metrics.json")["params"]:
            raise ValueError(f"{method}: selected parameters differ from VAL winner")
        save("dev", method, data, evaluate(method, params, data, truth, grid["seed"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val", "dev"))
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    protocol, starter, source_dir = inputs(args.starter, args.data_dir)
    data, truth = load_window(args.window, protocol["windows"][args.window], starter, source_dir)
    grid = read_json(GRID)
    with threadpool_limits(limits=1):
        if args.window == "val":
            tune(data, truth, grid)
        else:
            evaluate_dev(data, truth, grid)


if __name__ == "__main__":
    main()
