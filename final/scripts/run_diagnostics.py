"""Run stage-three diagnostics with VAL choices fixed before reading DEV."""

import argparse
import csv
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from classical_data import load_window
from diagnostic_pools import pool_metrics, pool_orders
from diagnostic_positions import attribute, rankings
from diagnostic_repeat_cap import repeat_cap
from diagnostic_report import render
from diagnostic_segments import ORACLE, segment_metrics
from diagnostic_truth import histories, partition_truth
from run_classical import GRID, VAL_RESULTS, inputs, read_json, sha256, write_json
from validate_predictions import PROJECT


WORK = PROJECT / "outputs/diagnostics"
PROPOSAL = PROJECT / "results/llm_setup_proposal.md"
POOL_LABELS = {"history": "история", "history ∪ ppr": "история ∪ ppr",
               "history ∪ als": "история ∪ als"}


def save_truth_counts(window, partitions):
    directory = PROJECT / "outputs" / window / "diagnostics"
    directory.mkdir(exist_ok=True)
    with (directory / "truth_breakdown.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("user_id", "relevant_count", "repeat_count", "new_count",
                         "sell_only_count", "no_history_count"))
        for uid, parts in partitions.items():
            repeats, sell_only, unseen = (len(parts[key]) for key in ("repeat", "sell_only", "unseen"))
            if repeats + sell_only + unseen:
                writer.writerow((uid, repeats + sell_only + unseen, repeats, sell_only + unseen,
                                  sell_only, unseen))


def diagnose(window, protocol, starter_path, source_dir):
    with threadpool_limits(limits=1):
        data, truth = load_window(window, protocol["windows"][window], starter_path, source_dir)
        buy, sell, own = histories(data)
        partitions, pair_counts, user_groups = partition_truth(data.users, truth, buy, sell)
        popularity = [data.assets[ix] for ix in data.popularity]
        latest = rankings(window, "latest_buy_or_sell", data.users, baseline=True)
        repeat = rankings(window, "repeat_pop", data.users)
        for uid in data.users:
            if latest[uid][:len(own[uid][:10])] != own[uid][:10]:
                raise ValueError("Saved recency prefix differs from the latest historical events")
            if not set(repeat[uid][:min(len(buy[uid]), 10)]) <= buy[uid]:
                raise ValueError("Saved repeat prefix contains a non-Buy asset")
        positions = {
            "latest_buy_or_sell": attribute(
                data.users, truth, latest, {uid: min(len(own[uid]), 10) for uid in data.users}, popularity),
            "repeat_pop": attribute(
                data.users, truth, repeat, {uid: min(len(buy[uid]), 10) for uid in data.users}, popularity),
        }
        grid = read_json(GRID)
        val = read_json(VAL_RESULTS)
        if val["grid_sha256"] != sha256(GRID):
            raise ValueError("Saved VAL parameters do not match the frozen grid")
        orders = pool_orders(window, data, own, popularity, val["selected"])
        pools, oracle = pool_metrics(data, truth, partitions, own, orders)
        slices = segment_metrics(window, data, truth, partitions, own, oracle, source_dir)
        out = PROJECT / "outputs" / window / "repeat_pop/metrics.json"
        repeat_metrics = read_json(out)
        if repeat_metrics["params"] != val["selected"]["repeat_pop"]:
            raise ValueError("repeat_pop parameters differ from the VAL selection")
        fair = repeat_cap(data, truth, repeat, buy, popularity, grid["repeat_slots_in_hybrids"])
    save_truth_counts(window, partitions)
    return {
        "users": len(data.users), "nonempty": sum(bool(truth.get(uid)) for uid in data.users),
        "pairs": pair_counts, "truth_groups": user_groups, "positions": positions,
        "pools": pools, "segments": slices, "repeat_pop": repeat_metrics, "repeat_pop_cap": fair,
    }


def choose(val):
    threshold = val["pools"]["popularity"][20]["recall_new"]
    eligible = [
        (name, depths[20]) for name, depths in val["pools"].items()
        if depths[20] is not None and depths[20]["recall_new"] >= threshold
    ]
    pool, _ = min(eligible, key=lambda item: (-item[1]["oracle_all"], -item[1]["recall_new"], item[0]))
    slices = [
        (f"{dimension} / {label}", dimension, label, segment)
        for dimension, labels in val["segments"].items() for label, segment in labels.items()
        if segment["nonempty"]
    ]
    _, dimension, label, _ = min(
        slices, key=lambda row: (-gap(row[3]), -row[3]["users"], row[0]))
    return {"pool": pool, "dimension": dimension, "label": label}


def gap(segment):
    scores = segment["methods"]
    return scores[ORACLE]["all"] - scores["repeat_pop"]["all"]


def write_proposal(val, choice):
    pool = choice["pool"]
    metrics = val["pools"][pool][20]
    baseline = val["pools"]["popularity"][20]
    segment = val["segments"][choice["dimension"]][choice["label"]]
    n = segment["users"]
    head = "\n\n".join(PROPOSAL.read_text(encoding="utf-8").strip().split("\n\n")[:2])
    selected = (
        f"По VAL для LLM-реранкера выбран **{POOL_LABELS.get(pool, pool)}@20**. Его oracle nDCG@10 all "
        f"равен **{metrics['oracle_all']:.6f}**, recall новых пар — **{metrics['recall_new']:.2%}** "
        f"при пороге popularity **{baseline['recall_new']:.2%}** "
        "([таблица 3](diagnostics.md#3-пулы-кандидатов)). "
        f"Приоритетный сегмент — **{choice['dimension']} / {choice['label']}** "
        f"(users={n}, nonempty={segment['nonempty']}). Разрыв oracle `история ∪ ppr@20` "
        f"и repeat_pop составляет **{gap(segment):+.6f}** "
        "([таблица 4](diagnostics.md#4-сегменты)). "
        "Пулы ALS на глубинах 20 и 50 остались вне сравнения, поскольку сохранён только Top-10."
    )
    PROPOSAL.write_text(head + "\n\n" + selected + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("window", choices=("val", "dev"))
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    protocol, starter, source_dir = inputs(args.starter, args.data_dir)
    if args.window == "val":
        val = diagnose("val", protocol, starter, source_dir)
        choice = choose(val)
        write_proposal(val, choice)
        WORK.mkdir(parents=True, exist_ok=True)
        write_json(WORK / "val.json", {"summary": val, "choice": choice, "proposal_sha256": sha256(PROPOSAL)})
        print(json.dumps(choice))
    else:
        locked = read_json(WORK / "val.json")
        if locked["proposal_sha256"] != sha256(PROPOSAL):
            raise ValueError("VAL proposal changed after selection")
        dev_path = WORK / "dev.json"
        write_json(dev_path, diagnose("dev", protocol, starter, source_dir))
        report = render(locked["summary"], read_json(dev_path), locked["choice"], gap, POOL_LABELS)
        (PROJECT / "results/diagnostics.md").write_text(report, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
