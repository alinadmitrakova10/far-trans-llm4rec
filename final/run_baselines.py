"""Reproduce HW2 and run the frozen FAR-Trans baseline protocol."""

import argparse
import hashlib
import json
import os
import platform
import runpy
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

if __package__:
    from .scripts.team_paths import hw2_root
else:
    from scripts.team_paths import hw2_root


PROJECT = Path(__file__).resolve().parent
HW2 = hw2_root(PROJECT.parent)
SOURCE = HW2 / "data/hw2/inputs/starter_used_in_colab.py"
DATA = HW2 / "data/hw2/temporal/raw"
METHODS = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")
SCORES = ("ndcg_at_10", "ndcg_at_10_nonempty")
COUNTS = ("users", "nonempty_truth_users", "empty_truth_users")
TOLERANCE = 1e-9
WINDOWS = {
    "val": ("2021-05-01", "hyperparameter selection only"),
    "dev": ("2021-07-01", "final method comparison"),
}
HORIZON = 60
DEV_LABEL_LIMIT = "2021-09-01"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8", newline="\n")


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def check_inputs(starter, data):
    sources = read_json(HW2 / "hw2/SOURCES.json")
    expected_starter = sources["local_input_sha256"]["starter_used_in_colab.py"]
    require(sha256(starter) == expected_starter, f"Starter SHA-256 differs: {starter}")
    for name, expected in sources["source_csv_sha256"].items():
        require(sha256(data / name) == expected, f"Dataset SHA-256 differs: {name}")
    return sources


def run_starter(starter, data, window, *flags):
    out = PROJECT / "outputs" / window / "baselines"
    command = [
        sys.executable, "-B", str(starter), "run",
        "--data-dir", str(data), "--output-dir", str(out), *flags,
    ]
    start = perf_counter()
    subprocess.run(command, check=True, env={**os.environ, "PYTHONHASHSEED": "42"})
    elapsed = perf_counter() - start
    metrics = read_json(out / "metrics.json")
    protocol = read_json(out / "protocol.json")
    require(metrics["protocol_hash"] == protocol["protocol_hash"],
            f"{window}: metrics and protocol hashes differ")
    return metrics, protocol, elapsed


def repro(starter, data, sources):
    reference = read_json(HW2 / "hw2/JUNE_RESULTS.json")["shared_baselines"]
    metrics, protocol, _ = run_starter(starter, data, "repro")
    methods = metrics["methods"]
    require(set(methods) == set(reference) == set(METHODS), "Unexpected methods")
    same_protocol = protocol["protocol_hash"] == sources["protocol_hash"]
    counts_match = all(methods[m][key] == reference[m][key] for m in METHODS for key in COUNTS)
    deltas = {m: [abs(methods[m][key] - reference[m][key]) for key in SCORES] for m in METHODS}
    passed = same_protocol and counts_match and max(map(max, deltas.values())) <= TOLERANCE
    lines = [
        "# Проверка воспроизводимости HW2",
        "",
        f"**Результат — {'совпало' if passed else 'расхождение'}.** "
        "Допуск для абсолютной разницы — `1e-9`.",
        "",
        "Стартер запущен с настройками HW2 по умолчанию. Cutoff — 2021-06-01, "
        "правый край окна — 2021-07-01 (исключительно), warm, candidate count 50, k=10, повторы разрешены.",
        "Сравнение выполнено с `shared_baselines` в "
        "[HW2 JUNE_RESULTS.json](../project_group_2module/hw2/JUNE_RESULTS.json).",
        "",
        f"Хеш протокола HW2 — `{sources['protocol_hash']}`.",
        f"Хеш нового прогона — `{protocol['protocol_hash']}`.",
        "Хеш протокола включает упорядоченный список пользователей.",
        f"В прогоне {len(protocol['users'])} пользователей, "
        f"{methods['popularity']['nonempty_truth_users']} с непустой truth и "
        f"{len(protocol['eligible_assets'])} eligible assets.",
        f"Размеры выборок по всем методам {'совпали' if counts_match else 'различаются'}.",
        "",
        "| Метод | HW2 all | Прогон all | Δ all | HW2 nonempty | Прогон nonempty | Δ nonempty |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in METHODS:
        ref_all, ref_nonempty = (reference[method][key] for key in SCORES)
        all_score, nonempty_score = (methods[method][key] for key in SCORES)
        delta_all, delta_nonempty = deltas[method]
        lines.append(
            f"| {method} | {ref_all} | {all_score} | {delta_all:g} | "
            f"{ref_nonempty} | {nonempty_score} | {delta_nonempty:g} |"
        )
    (PROJECT / "REPRO_CHECK.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    require(passed, "HW2 reproduction differs. See REPRO_CHECK.md.")


def freeze(starter_path, data, sources):
    repro_dir = PROJECT / "outputs/repro/baselines"
    repro_protocol = read_json(repro_dir / "protocol.json")
    reported_hash = repro_protocol.pop("protocol_hash")
    computed_hash = hashlib.sha256(json.dumps(repro_protocol, sort_keys=True).encode()).hexdigest()
    reference = read_json(HW2 / "hw2/JUNE_RESULTS.json")["shared_baselines"]
    observed = read_json(repro_dir / "metrics.json")["methods"]
    require(reported_hash == computed_hash == sources["protocol_hash"],
            "Run a successful HW2 reproduction before freezing VAL and DEV.")
    require(all(abs(observed[m][key] - reference[m][key]) <= TOLERANCE
                for m in METHODS for key in SCORES), "HW2 reproduction scores differ.")
    teaching = set(repro_protocol["users"])
    require(len(repro_protocol["users"]) == len(teaching) == 100, "Incorrect HW2 cohort size")

    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    protocol = {
        "starter": {
            "repository": "dryjins/RecSys-LLMs",
            "commit": "08d4e7343f65dc1ffe11113d11b497c74d163d4c",
            "path": "project/far-trans/starter.py",
            "upstream_sha256": "c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24",
            "local_hw2_path": "project_group_2module/data/hw2/inputs/starter_used_in_colab.py",
            "sha256": sources["local_input_sha256"]["starter_used_in_colab.py"],
        },
        "data_directory": "project_group_2module/data/hw2/temporal/raw",
        "source_csv_sha256": sources["source_csv_sha256"],
        "hw2_protocol_hash": reported_hash,
        "hw2_users_excluded": len(teaching),
        "rules": {
            "cohort": "warm",
            "warm": "customer profile before cutoff and at least one historical eligible Buy",
            "eligible_assets": "latest metadata before cutoff and a positive close price before cutoff",
            "history": "strictly before cutoff",
            "truth": "distinct eligible assets bought in [cutoff, end_exclusive)",
            "duplicate_policy": "exclude exact full-row duplicates",
            "negative_transaction_ids": "excluded",
            "repeat_allowed": True,
            "k": 10,
            "candidate_count": 50,
            "empty_truth_ndcg_at_10": 0,
            "user_cap": 2000,
            "user_order": "ascending (SHA-256 of UTF-8 string '42:' + user_id, user_id)",
            "seed": 42,
        },
        "windows": {},
    }
    for name, (cutoff, purpose) in WINDOWS.items():
        assets, profiles, history, truth, end, _ = starter.load_data(data, cutoff, HORIZON)
        warm = starter.select_users(profiles, history, "warm", 0, None)
        available = [uid for uid in warm if uid not in teaching]
        users = available[:protocol["rules"]["user_cap"]]
        users_path = PROJECT / f"users_{name}.txt"
        users_path.write_text("\n".join(users) + "\n", encoding="utf-8", newline="\n")
        protocol["windows"][name] = {
            "purpose": purpose,
            "cutoff": cutoff,
            "horizon_days": HORIZON,
            "end_exclusive": end,
            "warm_users_after_hw2_exclusion": len(available),
            "users": len(users),
            "users_file": users_path.name,
            "users_sha256": sha256(users_path),
            "nonempty_truth_users": sum(bool(truth.get(uid)) for uid in users),
            "eligible_assets": len(assets),
        }
        if name == "dev":
            pairs = {(uid, isin) for uid in users for isin in truth.get(uid, ())}
            dates = [
                row["timestamp"][:10]
                for row in starter.rows(data / "transactions.csv")
                if (row["customerID"], row["ISIN"]) in pairs
                and row["transactionType"] == "Buy" and int(row["transactionID"]) >= 0
                and cutoff <= row["timestamp"][:10] < end
            ]
            # Exact duplicate source rows have the same date and cannot change the maximum.
            require(dates and max(dates) < DEV_LABEL_LIMIT, "DEV labels violate the date limit")
            protocol["windows"][name]["last_label_date"] = max(dates)
            protocol["windows"][name]["last_label_date_upper_bound_exclusive"] = DEV_LABEL_LIMIT
            protocol["windows"][name]["last_label_date_check_passed"] = True
    write_json(PROJECT / "DEV_PROTOCOL.json", protocol)


def run_windows(starter, data, sources):
    frozen = read_json(PROJECT / "DEV_PROTOCOL.json")
    require(frozen["source_csv_sha256"] == sources["source_csv_sha256"]
            and frozen["starter"]["sha256"] == sources["local_input_sha256"]["starter_used_in_colab.py"],
            "Inputs differ from the frozen protocol")
    for name, window in frozen["windows"].items():
        users_path = PROJECT / window["users_file"]
        require(sha256(users_path) == window["users_sha256"], f"{name}: user file SHA-256 differs")
        users = users_path.read_text(encoding="utf-8").splitlines()
        metrics, protocol, elapsed = run_starter(
            starter, data, name, "--cutoff", window["cutoff"],
            "--horizon-days", str(window["horizon_days"]), "--cohort", "warm",
            "--users-file", str(users_path), "--candidate-count", "50",
        )
        require(protocol["cutoff"] == window["cutoff"]
                and protocol["end_exclusive"] == window["end_exclusive"]
                and protocol["cohort_selection"] == "warm"
                and protocol["users"] == users and len(users) == window["users"]
                and protocol["candidate_count"] == 50 and protocol["k"] == 10
                and not protocol["exclude_seen"]
                and protocol["source_sha256"] == frozen["source_csv_sha256"]
                and len(protocol["eligible_assets"]) == window["eligible_assets"],
                f"{name}: starter protocol differs from frozen settings")
        require(set(metrics["methods"]) == set(METHODS) and not metrics["custom_failures"],
                f"{name}: unexpected methods or failures")
        for method, scores in metrics["methods"].items():
            require(scores["users"] == window["users"]
                    and scores["nonempty_truth_users"] == window["nonempty_truth_users"],
                    f"{name}/{method}: evaluation cohort size differs")
        write_json(PROJECT / "outputs" / name / "baselines" / "runtime.json", {
            "seconds": elapsed,
            "scope": "one wall-clock starter invocation covering data loading, all four baselines, evaluation and output",
            "protocol_hash": protocol["protocol_hash"],
            "python": platform.python_version(),
            "platform": platform.system(),
            "python_hash_seed": 42,
        })


def report():
    lines = [
        "# FAR-Trans. Бейзлайны на VAL и DEV",
        "",
        "Время в таблице — wall-clock одного вызова стартера на окно. "
        "В него входят загрузка данных, расчёт четырёх бейзлайнов, оценка и запись файлов.",
        "",
        "| Окно | Метод | Users | Nonempty users | nDCG@10 all | nDCG@10 nonempty | Время окна, с |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in WINDOWS:
        out = PROJECT / "outputs" / name / "baselines"
        metrics = read_json(out / "metrics.json")
        runtime = read_json(out / "runtime.json")
        require(metrics["protocol_hash"] == runtime["protocol_hash"],
                f"{name}: metrics and runtime belong to different protocols")
        for method in METHODS:
            scores = metrics["methods"][method]
            all_score, nonempty_score = (scores[key] for key in SCORES)
            lines.append(
                f"| {name.upper()} | {method} | {scores['users']} | {scores['nonempty_truth_users']} | "
                f"{all_score:.6f} | {nonempty_score:.6f} | {runtime['seconds']:.2f} |"
            )
    results = PROJECT / "results"
    results.mkdir(exist_ok=True)
    (results / "baselines.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    steps = {"repro": repro, "freeze": freeze, "run": run_windows}
    parser.add_argument("step", choices=(*steps, "report"))
    parser.add_argument("--starter", type=Path, default=SOURCE)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    if args.step == "report":
        report()
        return
    sources = check_inputs(args.starter, args.data_dir)
    steps[args.step](args.starter, args.data_dir, sources)


if __name__ == "__main__":
    main()
