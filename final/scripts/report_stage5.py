"""Render the three append-only stage-five reports from locked VAL and DEV evidence."""

from diagnostic_report import pair, table
from run_classical import read_json
from run_stage5 import DEV, LOCK, STAGE_GRID, text_digest
from stage5_caps import CAP_METHODS
from stage5_segments import ORACLE
from validate_predictions import PROJECT


def write(name, lines):
    (PROJECT / "results" / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def v2_report(val, dev, grid):
    keys = ("users", "nonempty", "new_share", "repeat_pop", "repeat_ppr", ORACLE, "gap")
    formats = ("d", "d", ".1%", ".6f", ".6f", ".6f", "+.6f")
    rows = []
    for name, row in val["allowed_segments"].items():
        other = dev["segments"][name]
        label = f"**{name}**" if name == val["segment"] else name
        rows.append((label, *(pair(row[key], other[key], pattern) for key, pattern in zip(keys, formats, strict=True))))
    selected = val["segment"]
    v, d = val["allowed_segments"][selected], dev["segments"][selected]
    write("SEGMENTS_V2.md", [
        "# Сегменты v2",
        "",
        f"Порог допустимости — {grid['segment_min_val_nonempty']} пользователей с непустой truth на VAL. "
        "Длина истории и риск-профиль определены as-of cutoff. В ячейках VAL / DEV. "
        "Модели и oracle показаны по nDCG@10 all, repeat_pop и repeat_ppr взяты из этапа 2. "
        "[Правило до расчёта](STAGE5_RULES.md)",
        "",
        *table(("Сегмент", "Users", "Nonempty", "Новые покупки", "repeat_pop", "repeat_ppr",
                "Oracle история ∪ ppr@20", "Oracle − repeat_pop"), rows),
        "",
        f"Выбран **{selected}**. Разрыв **{v['gap']:+.6f}** на VAL и **{d['gap']:+.6f}** на DEV.",
        "",
        "V1 выбрал Predicted_Aggressive с 2 пользователями с непустой truth на VAL. "
        "Разрыв 0.375000 на VAL обнулился на DEV. Выбор v1 не сработал. "
        "[Исходный выбор v1](llm_setup_proposal.md)",
    ])


def cap_label(method, data):
    if method in CAP_METHODS:
        return f"{method} (cap={data['methods'][method]['params']['cap']})"
    return method


def cap_report(val, dev, grid):
    def cells(row):
        return tuple(f"{row[key]:.6f}" for key in ("ndcg_at_10", "ndcg_at_10_nonempty")) + (
            f"{row['fit_seconds']:.4f} / {row['recommend_seconds']:.4f}",)

    rows = []
    for method in CAP_METHODS:
        for trial in val["cap_trials"][method]:
            cap = trial["params"]["cap"]
            selected = cap == val["chosen_caps"][method]["cap"]
            rows.append((method, f"**{cap}**" if selected else cap,
                         *cells(trial), *(cells(dev["methods"][method]) if selected else ("—",) * 3)))
    comparisons = []
    for method, refs in dev["pairwise"].items():
        for ref, result in refs.items():
            comparisons.append((cap_label(method, dev), ref, f"{result['delta']:+.6f}",
                                f"[{result['low']:+.6f}, {result['high']:+.6f}]"))
    validations = [
        f"- {method} — {item['status']}, {item['users']} пользователей, {item['rows']} строк."
        for method, item in dev["validation"].items()
    ]
    winner = val["team_method"]
    val_score = val["candidates"][winner]["ndcg_at_10"]
    val_time = val["candidates"][winner]["recommend_seconds"]
    write("CAP_RESULTS.md", [
        "# Cap повторов и выбор командного метода",
        "",
        "Cap ограничивает общее число активов из Buy-истории в Top-10. При cap=10 дополнительного "
        "ограничения нет. Для сравнения VAL и DEV в таблице показаны nDCG@10 и время fit / recommend "
        "в секундах. На DEV прогнана одна выделенная конфигурация на семейство. [Правила](STAGE5_RULES.md)",
        "",
        *table(("Метод", "Cap", "VAL all", "VAL nonempty", "VAL fit / recommend",
                "DEV all", "DEV nonempty", "DEV fit / recommend"), rows),
        "",
        f"Командное правило выбрало **{cap_label(winner, dev)}**. "
        f"VAL nDCG@10 all — {val_score:.6f}, recommend — {val_time:.4f} с. "
        f"Кандидаты в пределах {grid['method_ndcg_tolerance_exclusive']:.3f} от максимума "
        f"в порядке времени — {', '.join(val['shortlist'])}. "
        "[Замороженный выбор VAL](stage5_val_lock.json)",
        "",
        "## Диагностическое парное сравнение на DEV",
        "",
        f"Разница рассчитана как nDCG@10 all метода минус сравнение на тех же пользователях. "
        f"Перцентильный bootstrap CI 95%, {grid['bootstrap_repeats']} повторов, seed {grid['seed']}.",
        "",
        *table(("Метод", "Сравнение", "Разница", "95% CI"), comparisons),
        "",
        "## Валидация DEV",
        "",
        *validations,
    ])


def team_report(val, dev):
    winner = val["team_method"]
    w = dev["methods"][winner]
    v = val["candidates"][winner]
    segment = val["segment"]
    v_segment, d_segment = val["allowed_segments"][segment], dev["segments"][segment]
    protocol = read_json(PROJECT / "DEV_PROTOCOL.json")["windows"]
    val_first, dev_first = protocol["val"], protocol["dev"]
    ppr_trials = val["cap_trials"]["repeat_ppr_cap"]
    initial = next(row for row in ppr_trials if row["params"]["cap"] == 3)
    chosen = val["candidates"]["repeat_ppr_cap"]
    previous = dev["methods"]["repeat_ppr"]["ndcg_at_10"]
    current = dev["methods"]["repeat_ppr_cap"]["ndcg_at_10"]
    rows = [
        (f"**{cap_label(method, dev)}**" if method == winner else cap_label(method, dev),
         f"{row['ndcg_at_10']:.6f}", f"{row['ndcg_at_10_nonempty']:.6f}", f"{row['recommend_seconds']:.4f}")
        for method, row in dev["methods"].items()
    ]
    confidence = dev["pairwise"][winner]
    ci = " и ".join(
        f"{name} {row['delta']:+.6f} [{row['low']:+.6f}, {row['high']:+.6f}]"
        for name, row in confidence.items()
    )
    write("DEV_RESULTS.md", [
        "# FAR-Trans Ranker — итог для команды",
        "",
        f"**Протокол.** VAL с {val_first['cutoff']} до {val_first['end_exclusive']} для выбора, "
        f"DEV с {dev_first['cutoff']} до {dev_first['end_exclusive']} для сравнения. Правая граница исключена. "
        "В каждом окне 2000 warm-пользователей после исключения учебной сотни HW2. "
        f"VAL / DEV — {val_first['nonempty_truth_users']} / {dev_first['nonempty_truth_users']} с непустой truth, "
        f"{val_first['eligible_assets']} / {dev_first['eligible_assets']} eligible assets. "
        "История строго до cutoff. Пустая truth даёт ноль в all. Последняя метка DEV — "
        f"{dev_first['last_label_date']}, до 2021-09-01. [Протокол](../DEV_PROTOCOL.md)",
        "",
        "## DEV",
        "",
        *table(("Метод", "nDCG@10 all", "nDCG@10 nonempty", "Recommend, с"), rows),
        "",
        "## Четыре вывода",
        "",
        "- Повторы составили 62.7% / 69.5% relevant-пар на VAL / DEV. Новые активы — 37.3% / 30.5%.",
        "- Собственный префикс repeat_pop дал 93.2% / 97.5% суммарного DCG. Добивки дали 6.8% / 2.5%.",
        "- Oracle истории ∪ ppr@20 равен 0.184467 / 0.130061. В сегменте "
        f"{segment} разрыв с repeat_pop — {v_segment['gap']:+.6f} / {d_segment['gap']:+.6f}.",
        f"- В сетке repeat_ppr переход с cap=3 на выбранный cap={chosen['params']['cap']} "
        f"поднял VAL all с {initial['ndcg_at_10']:.6f} до {chosen['ndcg_at_10']:.6f}. "
        f"На DEV выбранный вариант дал {current:.6f} против {previous:.6f} у repeat_ppr этапа 2.",
        "",
        "**Что не сработало.** Сегмент v1 Predicted_Aggressive имел разрыв 0.375000 на VAL "
        "при 2 пользователях с непустой truth, а на DEV разрыв обнулился. Recall новых пар "
        "у истории ∪ ppr@20 на DEV упал ниже порога popularity — 23.87% против 24.69%. "
        "[Диагностика](diagnostics.md) · [Сегменты v2](SEGMENTS_V2.md)",
        "",
        f"**Командный метод.** {cap_label(winner, dev)} выбран по VAL "
        f"({v['ndcg_at_10']:.6f}). Его DEV all — {w['ndcg_at_10']:.6f}. "
        f"Парные разницы и диагностические 95% CI против {ci}. [Сетка и CI](CAP_RESULTS.md)",
        "",
        "**LLM-эксперимент.** Фиксируем до трёх первых Buy-повторов по repeat_pop. "
        "Для оставшихся позиций LLM выбирает новые активы из первых 20 кандидатов PPR "
        "после исключения Buy и Sell истории. Контроль заполняет те же позиции исходным "
        "порядком PPR на том же пуле. Отдельно сравниваем с предоставленным LLMRank "
        "на тех же пользователях DEV и по той же метрике.",
        "",
        "## Вклад участников",
        "",
        "- Участник __________ · вклад __________",
        "- Участник __________ · вклад __________",
        "- Участник __________ · вклад __________",
    ])


def main():
    val, dev, grid = read_json(LOCK), read_json(DEV), read_json(STAGE_GRID)
    if dev["val_lock_sha256"] != text_digest(LOCK):
        raise ValueError("DEV evidence belongs to a different VAL lock")
    v2_report(val, dev, grid)
    cap_report(val, dev, grid)
    team_report(val, dev)


if __name__ == "__main__":
    main()
