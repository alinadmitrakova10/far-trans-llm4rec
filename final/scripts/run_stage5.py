"""Lock stage-five choices on VAL and evaluate the chosen caps on DEV."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from classical_data import load_window
from report_classical import baseline_predictions, time_baseline, user_scores
from run_classical import BASELINES, GRID, VAL_RESULTS, inputs, read_json, save, write_json
from stage5_caps import CAP_METHODS, evaluate
from stage5_segments import select_v2, stages
from validate_predictions import PROJECT


STAGE_GRID = PROJECT / "STAGE5_GRID.json"
RULES = PROJECT / "results/STAGE5_RULES.md"
LOCK = PROJECT / "results/stage5_val_lock.json"
DEV = PROJECT / "results/stage5_dev_evidence.json"
COMPARE_TO = ("latest_buy_or_sell", "repeat_pop")


def text_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def stage2_choices():
    stage2 = read_json(VAL_RESULTS)
    if stage2["grid_sha256"] != text_digest(GRID):
        raise ValueError("Stage-two VAL choices differ from the frozen grid")
    return stage2["selected"]


def cap_params(method, cap, selected):
    original = selected[method.removesuffix("_cap")]
    params = {"cap": cap, "half_life_days": original["half_life_days"]}
    if method == "repeat_ppr_cap":
        if original["base"] != selected["ppr"]:
            raise ValueError("Stage-two PPR selections disagree")
        params["base"] = original["base"]
    return params


def method_order(rows, tolerance):
    highest = max(row["ndcg_at_10"] for row in rows.values())
    shortlist = [method for method, row in rows.items() if highest - row["ndcg_at_10"] < tolerance]
    return sorted(shortlist, key=lambda name: (rows[name]["recommend_seconds"], -rows[name]["ndcg_at_10"], name))


def run_val(data, truth, source_dir, grid, prior):
    segments = stages("val", data, truth, source_dir, prior["ppr"])
    allowed, segment = select_v2(segments, grid["segment_min_val_nonempty"])
    if prior["repeat_pop"]["half_life_days"] != prior["repeat_ppr"]["half_life_days"]:
        raise ValueError("Frozen repeat decay differs between methods")

    out = PROJECT / "outputs/val"
    baseline = read_json(out / "baselines/metrics.json")["methods"]
    saved, _ = baseline_predictions(out / "baselines", data.users, set(data.assets))
    candidates = {
        method: {**baseline[method], **time_baseline(method, data, saved[method])}
        for method in BASELINES
    }
    for method, params in prior.items():
        candidates[method] = read_json(out / method / "metrics.json")
        if candidates[method]["params"] != params:
            raise ValueError(f"{method}: saved VAL output differs from the frozen configuration")
    trials, picked = {}, {}
    for method in CAP_METHODS:
        evaluated = [evaluate(method, cap_params(method, cap, prior), data, truth) for cap in grid["caps"]]
        trials[method] = [trial[0] for trial in evaluated]
        best = min(evaluated, key=lambda trial: (-trial[0]["ndcg_at_10"], trial[0]["params"]["cap"]))
        save("val", method, data, best)
        candidates[method] = best[0]
        picked[method] = best[0]["params"]
    shortlist = method_order(candidates, grid["method_ndcg_tolerance_exclusive"])
    write_json(LOCK, {
        "stage5_grid_sha256": text_digest(STAGE_GRID), "rules_sha256": text_digest(RULES),
        "stage2_selection_sha256": text_digest(VAL_RESULTS),
        "segment": segment, "allowed_segments": allowed, "cap_trials": trials,
        "chosen_caps": picked, "candidates": candidates, "shortlist": shortlist,
        "team_method": shortlist[0],
    })
    print(f"VAL team method: {shortlist[0]}", flush=True)


def stage2_dev_scores(prior):
    out = PROJECT / "outputs/dev"
    table = (PROJECT / "results/classical.md").read_text(encoding="utf-8").splitlines()
    baseline_times = {}
    for line in table:
        if line.startswith("| "):
            row = [field.strip() for field in line.strip("|").split("|")]
            if row[0] in BASELINES:
                baseline_times[row[0]] = float(row[6])
    baseline = read_json(out / "baselines/metrics.json")["methods"]
    scores = {method: {**baseline[method], "recommend_seconds": baseline_times[method]}
              for method in BASELINES}
    scores.update({method: read_json(out / method / "metrics.json") for method in prior})
    return scores


def comparisons(methods, scores, users, grid):
    out = PROJECT / "outputs/dev"

    def load(method):
        baseline = method in BASELINES
        path = out / ("baselines" if baseline else method) / "per_user.csv"
        values = user_scores(path, users, method if baseline else None)
        if abs(values.mean() - scores[method]["ndcg_at_10"]) > 1e-12:
            raise ValueError(f"{method}: saved per-user scores differ from the DEV mean")
        return values

    cached = {method: load(method) for method in dict.fromkeys((*methods, *COMPARE_TO))}
    picks = np.random.default_rng(grid["seed"]).integers(
        0, len(users), size=(grid["bootstrap_repeats"], len(users)))
    result = {}
    for method in methods:
        result[method] = {}
        for ref in COMPARE_TO:
            diff = cached[method] - cached[ref]
            low, high = np.quantile(diff[picks].mean(axis=1), [0.025, 0.975])
            result[method][ref] = {"delta": float(diff.mean()), "low": float(low), "high": float(high)}
    return result


def run_dev(data, truth, source_dir, grid, prior, locked):
    current_hashes = (text_digest(STAGE_GRID), text_digest(RULES), text_digest(VAL_RESULTS))
    locked_hashes = tuple(locked[key] for key in (
        "stage5_grid_sha256", "rules_sha256", "stage2_selection_sha256"))
    if locked_hashes != current_hashes:
        raise ValueError("VAL lock no longer matches the selection rules or frozen parameters")
    if set(locked["chosen_caps"]) != set(CAP_METHODS):
        raise ValueError("VAL lock does not select one cap per family")

    segments = stages("dev", data, truth, source_dir, prior["ppr"])
    scores, validations = stage2_dev_scores(prior), {}
    for method, params in locked["chosen_caps"].items():
        if params != cap_params(method, params["cap"], prior) or params["cap"] not in grid["caps"]:
            raise ValueError(f"{method}: parameters differ from the frozen model or cap grid")
        save("dev", method, data, evaluate(method, params, data, truth))
        scores[method] = read_json(PROJECT / "outputs/dev" / method / "metrics.json")
        validations[method] = scores[method]["prediction_validation"]
    methods = tuple(dict.fromkeys((*CAP_METHODS, locked["team_method"])))
    paired = comparisons(methods, scores, data.users, grid)
    write_json(DEV, {
        "val_lock_sha256": text_digest(LOCK),
        "segments": {key: segments[key] for key in locked["allowed_segments"]},
        "methods": scores, "pairwise": paired, "validation": validations,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val", "dev"))
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    protocol, starter, source_dir = inputs(args.starter, args.data_dir)
    grid, prior = read_json(STAGE_GRID), stage2_choices()
    with threadpool_limits(limits=1):
        data, truth = load_window(args.window, protocol["windows"][args.window], starter, source_dir)
        if args.window == "val":
            run_val(data, truth, source_dir, grid, prior)
        else:
            run_dev(data, truth, source_dir, grid, prior, read_json(LOCK))


if __name__ == "__main__":
    main()
