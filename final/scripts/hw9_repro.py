"""Reproduce the two HW9 anchors before any VAL/DEV extension."""

import argparse
import hashlib
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
from zipfile import ZipFile

from threadpoolctl import threadpool_limits

from hw9_builders import ALINA_REF, DARIA_REF, TOKENIZER_REVISION, d2, fit_tfidf, load_slice, read_pool, tokenizer, tfidf_rank, u1
from run_classical import inputs, write_json
from team_paths import hw2_root
from validate_predictions import PROJECT


EXPECTED = "50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417"
HANDOFF_SHA = "5bd3fc0b581fd48b88be1f088d0eb6b66d4b94a3c11546cd765c3f89a3797382"
OUT = PROJECT / "results/HW9_REPRO.md"
DEFAULT_TOKENIZER = PROJECT / ".local/qwen-tokenizer"
DEFAULT_EXPORT = (PROJECT.parent.parent / "far-trans-llm4rec-daria/hw9_ranker/outputs/team/alina/tfidf_top20.csv")


def summarize(starter, pools, users, truth):
    rows = [
        {"ndcg_at_10": starter.ndcg10(pools[uid][:10], truth.get(uid, set())),
         "relevant_count": len(truth.get(uid, ()))}
        for uid in users
    ]
    covered = sum(len(set(pools[uid]) & truth.get(uid, set())) for uid in users)
    return {**starter.aggregate(rows), "covered_pairs": covered}


def reproduce(source_dir, starter, tok_path, export):
    hw2 = hw2_root(PROJECT.parent)
    with ZipFile(hw2 / "data/hw2/inputs/team5_alina_t4_protocol_check.zip") as package:
        shared = json.loads(package.read("protocol.json"))
    saved_hash = shared.pop("protocol_hash")
    observed_hash = hashlib.sha256(json.dumps(shared, sort_keys=True).encode()).hexdigest()
    if observed_hash != EXPECTED or saved_hash != EXPECTED:
        raise ValueError("Unexpected HW9 protocol hash")
    cutoff = shared["cutoff"]
    assets, profiles, history, truth, end, _ = starter.load_data(source_dir, cutoff, 30)
    users = shared["users"]
    if end != shared["end_exclusive"] or len(users) != 100 or set(assets) != set(shared["eligible_assets"]):
        raise ValueError("HW9 cohort, dates, or eligible assets differ")
    if sum(len(truth.get(uid, ())) for uid in users) != 18 or sum(bool(truth.get(uid)) for uid in users) != 11:
        raise ValueError("HW9 truth differs from the expected 11 users and 18 pairs")
    u1_ranked = u1(load_slice(source_dir, cutoff), users)
    scores = {"u1": summarize(starter, u1_ranked, users, truth)}
    print("U1", scores["u1"], flush=True)

    tok = tokenizer(tok_path)
    events = starter.scan_recent_events(source_dir, cutoff, assets)
    dense, neighbors, _ = fit_tfidf(users, assets, profiles, history, events, cutoff, tok)
    pop_scores = starter.popularity_scores(history, assets)
    raw = tfidf_rank(dense, neighbors, users, history, assets, pop_scores, raw_hw9=True)
    top20 = tfidf_rank(dense, neighbors, users, history, assets, pop_scores)
    completed = d2(top20, users, starter.order(pop_scores))
    scores["tfidf_knn"] = summarize(starter, raw, users, truth)
    scores["tfidf_d2"] = summarize(starter, completed, users, truth)
    print("TF-IDF", scores["tfidf_knn"], "D2", scores["tfidf_d2"], flush=True)
    exact_users = None
    if export.is_file():
        if hashlib.sha256(export.read_bytes()).hexdigest() != HANDOFF_SHA:
            raise ValueError("June TF-IDF handoff checksum differs")
        handoff = read_pool(export, "tfidf_knn", assets)
        exact_users = sum(top20[uid] == handoff.get(uid, []) for uid in users)
    passed = (f"{scores['u1']['ndcg_at_10']:.4f}" == "0.0244"
              and scores["u1"]["covered_pairs"] == 12
              and f"{scores['tfidf_knn']['ndcg_at_10']:.4f}" == "0.0450"
              and f"{scores['tfidf_d2']['ndcg_at_10']:.4f}" == "0.0450"
              and exact_users in (None, len(users)))
    return {"passed": passed, "protocol_hash": EXPECTED, "scores": scores,
            "handoff_exact_users": exact_users}


def report(result):
    scores = result["scores"]
    matches = {
        "u1": f"{scores['u1']['ndcg_at_10']:.4f}" == "0.0244" and scores["u1"]["covered_pairs"] == 12,
        "tfidf_knn": f"{scores['tfidf_knn']['ndcg_at_10']:.4f}" == "0.0450",
        "tfidf_d2": f"{scores['tfidf_d2']['ndcg_at_10']:.4f}" == "0.0450",
    }
    lines = [
        "# Воспроизведение пулов ДЗ9", "",
        f"Июнь 2021, 100 warm-пользователей, 11 покупателей, 18 relevant-пар. Хеш протокола — `{EXPECTED}`.",
        f"Итог проверки — **{'совпало' if result['passed'] else 'расхождение'}**.", "",
        "| Метод | Ожидание all | Из кода all | Nonempty | Покрытие пула | Сверка |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for key, name in (("u1", "U1@20, исходный Top-10"), ("tfidf_knn", "TF-IDF user-kNN ДЗ9"),
                      ("tfidf_d2", "TF-IDF@20 + D2, исходный Top-10")):
        row = scores[key]
        lines.append(f"| {name} | {'0.0244' if key == 'u1' else '0.0450'} | "
                     f"{row['ndcg_at_10']:.9f} | {row['ndcg_at_10_nonempty']:.9f} | "
                     f"{row['covered_pairs']}/18 | {'совпало' if matches[key] else 'расхождение'} |")
    exact = result["handoff_exact_users"]
    if exact is not None:
        lines.extend(["", f"Переданный TF-IDF Top-20 совпал по всем позициям у **{exact}/100** пользователей."])
    lines.extend([
        "", f"[Код U1 и D2](https://github.com/alinadmitrakova10/far-trans-llm4rec/tree/{DARIA_REF}/hw9_ranker) "
        f"и [код TF-IDF и user-kNN Алины](https://github.com/alinadmitrakova10/far-trans-llm4rec/tree/{ALINA_REF}) "
        "закреплены в final/vendor/hw9. User-kNN сохраняет k=20 и исходное правило голосования. "
        "Параметр глубины открывает тот же порядок положительных оценок до 20 для передачи в D2. "
        f"Для общего ограничения профиля на 512 токенов использован токенизатор Qwen ревизии `{TOKENIZER_REVISION}`.",
    ])
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--tfidf-export", type=Path, default=DEFAULT_EXPORT)
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    args = parser.parse_args()
    try:
        _, starter_path, source_dir = inputs(args.starter, args.data_dir)
        starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
        with threadpool_limits(limits=1):
            result = reproduce(source_dir, starter, args.tokenizer, args.tfidf_export)
    except (ImportError, OSError, ValueError) as error:
        OUT.write_text(f"# Воспроизведение пулов ДЗ9\n\nПроверка остановлена. {error}\n", encoding="utf-8")
        raise
    report(result)
    write_json(OUT.with_suffix(".json"), result)
    if not result["passed"]:
        raise SystemExit("HW9 reproduction differs. See HW9_REPRO.md.")


if __name__ == "__main__":
    main()
