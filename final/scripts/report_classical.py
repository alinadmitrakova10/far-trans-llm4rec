"""Validate saved rankings and assemble the DEV comparison and VAL grid report."""

import argparse
import csv
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from classical_data import fill_rankings, load_window
from run_classical import BASELINES, GRID, VAL_RESULTS, inputs, read_json, write_json
from validate_predictions import HEADER, PROJECT, validate, window_reference


def baseline_predictions(out, users, eligible):
    path = out / "predictions.csv"
    groups = {method: [] for method in BASELINES}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        if tuple(next(reader, ())) != HEADER:
            raise ValueError(f"{path}: unexpected header")
        for row in reader:
            if len(row) != len(HEADER) or row[0] not in groups:
                raise ValueError(f"{path}: unexpected baseline row")
            groups[row[0]].append(row)

    results = {}
    with TemporaryDirectory() as scratch:
        for method, rows in groups.items():
            split = Path(scratch) / f"{method}.csv"
            with split.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(HEADER)
                writer.writerows(rows)
            results[method] = validate(split, users, eligible, method)
    return groups, results


def time_baseline(method, data, expected):
    """Measure model-specific work and require the exact stage-one rankings."""
    starter = data.starter
    start = perf_counter()
    pop = starter.popularity_scores(data.history, data.raw_assets)
    if method == "cbf":
        features = {isin: starter.tokens(row) for isin, row in data.raw_assets.items()}
    elif method in ("latest_buy", "latest_buy_or_sell"):
        last = {}
        for uid in data.users:
            latest = {}
            for day, isin, kind in data.events[uid]:
                if method == "latest_buy" and kind != "Buy":
                    continue
                latest[isin] = max(latest.get(isin, day), day)
            last[uid] = {isin: date.fromisoformat(day).toordinal() for isin, day in latest.items()}
    fit_seconds = perf_counter() - start

    start = perf_counter()
    popular = starter.order(pop)
    additions = 0
    if method == "popularity":
        rankings = [popular[:10] for _ in data.users]
    elif method == "cbf":
        rankings = []
        for uid in data.users:
            scores = starter.content_scores(data.history[uid], features)
            if any(scores.values()):
                rankings.append(starter.order(scores)[:10])
            else:
                rankings.append(popular[:10])
                additions += 10
    else:
        rankings, additions = fill_rankings(
            (starter.order(last[uid])[:10] for uid in data.users), popular)
    recommend_seconds = perf_counter() - start
    actual = [
        [method, uid, str(rank), isin]
        for uid, items in zip(data.users, rankings, strict=True)
        for rank, isin in enumerate(items, 1)
    ]
    if actual != expected:
        raise ValueError(f"{method}: timing replay differs from stage-one predictions")
    return {
        "fit_seconds": fit_seconds, "recommend_seconds": recommend_seconds,
        "popularity_additions": additions, "params": {},
    }


def user_scores(path, users, method=None):
    values = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if method is not None and row["method"] != method:
                continue
            uid = row["user_id"]
            score = float(row["ndcg_at_10"])
            if uid in values or not 0 <= score <= 1:
                raise ValueError(f"{path}: duplicated user or invalid nDCG")
            values[uid] = score
    if set(values) != set(users):
        raise ValueError(f"{path}: per-user coverage differs")
    return np.array([values[uid] for uid in users])


def parameters(row):
    def format_params(params):
        return ", ".join(f"{key}=({format_params(value)})" if isinstance(value, dict)
                         else f"{key}={value}" for key, value in params.items())

    return format_params(row["params"]) or "По умолчанию"


def show_scores(row):
    return (f"{row['users']} | {row['nonempty_truth_users']} | "
            f"{row['ndcg_at_10']:.6f} | {row['ndcg_at_10_nonempty']:.6f} | "
            f"{row['fit_seconds']:.3f} | {row['recommend_seconds']:.3f} | "
            f"{row['popularity_additions']}")


def report(starter_path, data_dir):
    protocol, starter_path, data_dir = inputs(starter_path, data_dir)
    grid = read_json(GRID)
    methods = tuple(grid["methods"])
    dev, _ = load_window("dev", protocol["windows"]["dev"], starter_path, data_dir)
    statuses, baseline_rows = {}, {}
    for window in ("val", "dev"):
        users, eligible = window_reference(window)
        out = PROJECT / "outputs" / window
        baseline_rows[window], statuses[window] = baseline_predictions(out / "baselines", users, eligible)
        for method in methods:
            statuses[window][method] = validate(out / method / "predictions.csv", users, eligible, method)

    out = PROJECT / "outputs/dev"
    baseline = read_json(out / "baselines/metrics.json")["methods"]
    val = read_json(VAL_RESULTS)
    experiments = {method: read_json(out / method / "metrics.json") for method in methods}
    rows = {
        method: {**baseline[method], **time_baseline(method, dev, baseline_rows["dev"][method])}
        for method in BASELINES
    }
    rows.update(experiments)
    best = max(experiments, key=lambda method: experiments[method]["ndcg_at_10"])
    best_overall = max(rows, key=lambda method: rows[method]["ndcg_at_10"])

    def scores_for(method):
        baseline_method = method in BASELINES
        path = out / ("baselines" if baseline_method else method) / "per_user.csv"
        scores = user_scores(path, dev.users, method if baseline_method else None)
        if abs(scores.mean() - rows[method]["ndcg_at_10"]) > 1e-12:
            raise ValueError(f"{method}: per-user mean differs from the reported metric")
        return scores

    reference = scores_for("latest_buy")
    draws = np.random.default_rng(42).integers(0, len(dev.users), (1000, len(dev.users)))

    def comparison(method, scope):
        delta = scores_for(method) - reference
        lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
        return (
            f"- Лучший {scope} — **`{method}`** ({rows[method]['ndcg_at_10']:.6f}). "
            f"Разница nDCG@10 all с `latest_buy` — **{delta.mean():+.6f}**. "
            f"Парный 95% bootstrap CI — **[{lo:+.6f}, {hi:+.6f}]**."
        )

    comparisons = [comparison(best, "из семи новых методов")]
    if best_overall != best:
        comparisons.append(comparison(best_overall, "среди всех методов"))

    lines = [
        "# FAR-Trans. Классические рекомендеры",
        "",
        "## DEV",
        "",
        "| Method | Users | Nonempty users | nDCG@10 all | nDCG@10 nonempty | Fit s | Recommend s | Добивки | Гиперпараметры |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for method, row in rows.items():
        lines.append(f"| {method} | {show_scores(row)} | {parameters(row)} |")
    lines.extend([
        "",
        "Fit и recommend измерены отдельно, без общей загрузки данных, оценки и записи CSV. "
        "Для бейзлайнов этапа 1 время измерено повторной генерацией, которая "
        "воспроизвела все сохранённые ранжирования. "
        "Метрики взяты из исходного прогона. Добивки считают позиции, добавленные "
        "глобальной популярностью. Для `popularity` это единственный метод ранжирования, "
        "поэтому добивок нет.",
        "",
        "## Парное сравнение с latest_buy",
        "",
        *comparisons,
        "",
        "Перцентильные интервалы рассчитаны по 1000 парным выборкам пользователей с возвращением, seed 42. "
        "Они служат диагностикой после сравнения методов на DEV.",
        "",
        "## Сетка VAL",
        "",
        "Жирным выделена конфигурация с максимальным nDCG@10 all для каждого метода. "
        "При равенстве выбирается более ранняя строка зафиксированной сетки.",
        "",
        "| Method | Гиперпараметры | Users | Nonempty users | nDCG@10 all | nDCG@10 nonempty | Fit s | Recommend s | Добивки |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for method, variants in val["trials"].items():
        for row in variants:
            params = parameters(row)
            if row["params"] == val["selected"][method]:
                params = f"**{params}**"
            lines.append(f"| {method} | {params} | {show_scores(row)} |")
    lines.extend([
        "",
        "В каждом окне все семь новых файлов и четыре раздела объединённого файла "
        "бейзлайнов прошли [валидатор](classical_validation.json). "
        "Каждая проверка покрыла 2000 пользователей и 20 000 рекомендаций.",
    ])
    (PROJECT / "results/classical.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(PROJECT / "results/classical_validation.json", statuses)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    report(args.starter, args.data_dir)


if __name__ == "__main__":
    main()
