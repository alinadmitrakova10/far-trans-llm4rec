"""Render paired VAL and DEV diagnostics from cached summaries."""

from diagnostic_pools import DEPTHS, POOL_NAMES
from diagnostic_segments import METHODS, ORACLE


def fmt(value, pattern=".6f"):
    return format(value, pattern) if value is not None else "н/д"


def pair(val, dev, pattern=".6f"):
    return f"{fmt(val, pattern)} / {fmt(dev, pattern)}"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows)]


def truth_rows(val, dev):
    labels = [
        ("Только повторы, users", "truth_groups", "repeat_only"),
        ("Только новые, users", "truth_groups", "new_only"),
        ("Смешанные, users", "truth_groups", "mixed"),
        ("Повторы, пары", "pairs", "repeat"),
        ("Новые, только в Sell-истории, пары", "pairs", "sell_only"),
        ("Новые, без Buy и Sell в истории, пары", "pairs", "unseen"),
        ("Все новые, пары", "pairs", "new"),
        ("Всего relevant-пар", "pairs", "total"),
    ]

    def cell(data, family, key):
        counts = data[family]
        total = sum(counts.values())
        if key == "total":
            return str(total)
        count = total - counts["repeat"] if key == "new" else counts.get(key, 0)
        return f"{count} ({count / total:.1%})"

    for label, family, key in labels:
        yield label, cell(val, family, key), cell(dev, family, key)


def pool_rows(val, dev, labels):
    keys = ("recall_all", "recall_repeat", "recall_new", "recall_new_excluding_history")
    for name in POOL_NAMES:
        for depth in DEPTHS:
            v, d = (row["pools"][name][str(depth)] or {} for row in (val, dev))
            yield (labels.get(name, name), depth, *(pair(v.get(key), d.get(key), ".2%") for key in keys),
                   pair(v.get("oracle_all"), d.get("oracle_all")))


def segment_rows(val, dev):
    def scores(row, method):
        values = row.get("methods", {}).get(method, {})
        return pair(values.get("all"), values.get("nonempty"))

    for dimension in dict.fromkeys((*val["segments"], *dev["segments"])):
        val_labels, dev_labels = (row["segments"].get(dimension, {}) for row in (val, dev))
        for label in dict.fromkeys((*val_labels, *dev_labels)):
            v, d = val_labels.get(label, {}), dev_labels.get(label, {})
            yield (f"{dimension} / {label}", pair(v.get("users", 0), d.get("users", 0), "d"),
                   pair(v.get("nonempty", 0), d.get("nonempty", 0), "d"),
                   pair(v.get("new_share"), d.get("new_share"), ".1%"),
                   *(f"{scores(v, method)} · {scores(d, method)}" for method in (*METHODS, ORACLE)))


def render(val, dev, choice, gap, labels):
    lines = [
        "# FAR-Trans. Диагностика классических методов",
        "",
        "В парных ячейках VAL стоит слева, DEV справа. Использованы списки пользователей, "
        "правила eligible assets и сохранённые оценки этапов 1–2. Oracle и диагностическая "
        "строка рассчитаны функцией nDCG@10 стартера.",
        "",
        "## 1. Разложение truth",
        "",
        "Повтор означает покупку ISIN из Buy-истории до cutoff. Новые покупки включают Sell-only "
        "и активы без предыдущих Buy и Sell. Единица учёта пар — уникальный user–ISIN. "
        "Доли пользователей рассчитаны среди пользователей с непустой truth.",
        "",
        *table(("Группа", "VAL", "DEV"), truth_rows(val, dev)),
        "",
        "Число покупок каждого типа по пользователям сохранено в "
        "[VAL CSV](../outputs/val/diagnostics/truth_breakdown.csv) и "
        "[DEV CSV](../outputs/dev/diagnostics/truth_breakdown.csv).",
        "",
        "## 2. Вклад позиций",
        "",
        "Собственные позиции образуют исходный префикс. Для latest_buy_or_sell это история "
        "Buy и Sell, для repeat_pop — Buy. Остальные позиции заполнены популярностью. "
        "Доли DCG рассчитаны по сумме ненормированных gain по окну.",
        "",
    ]
    positions = []
    for method, v in val["positions"].items():
        d = dev["positions"][method]
        positions.append((method, pair(v["own_fraction"], d["own_fraction"], ".1%"),
                          pair(v["fill_fraction"], d["fill_fraction"], ".1%"),
                          pair(v["own_positions_mean"], d["own_positions_mean"], ".3f")))
    lines.extend([
        *table(("Метод", "Свой DCG", "DCG добивок", "Свои позиции в Top-10, среднее"), positions),
        "",
        "## 3. Пулы кандидатов",
        "",
        "История содержит eligible ISIN из Buy и Sell до cutoff и упорядочена по давности "
        "последнего события. Объединение ставит историю первой, затем добавляет уникальные "
        "ISIN генератора до лимита. Генераторы продолжают порядок этапа 1 или 2, включая "
        "популярность при исчерпании кандидатов там, где она была предусмотрена. Пул только "
        "из истории имеет естественную длину. Top-10 рассчитанных генераторов совпал "
        "с сохранёнными выдачами. Для itemknn, assoc_rules и ppr пересчитаны только "
        "детерминированные статистики и ранжирования по замороженным конфигурациям.",
        "",
        "В колонке «новые без истории» Buy и Sell исключены до ограничения глубины. "
        "Знаменатель включает все новые пары, в том числе Sell-only. Oracle ставит relevant "
        "из пула на первые места и нормирует по полной truth, включая цели вне пула.",
        "",
        *table(("Пул", "Глубина", "Recall все", "Recall повторы", "Recall новые",
                "Recall новые без истории", "Oracle nDCG@10 all"), pool_rows(val, dev, labels)),
        "",
        "Для ALS сохранены Top-10 и per-user оценки. Факторы и ранги дальше десятого места "
        "отсутствуют, поэтому глубокие пулы ALS и история ∪ ALS помечены «н/д».",
        "",
        "## 4. Сегменты",
        "",
        "Длина истории измерена в уникальных eligible ISIN с Buy или Sell до cutoff. "
        "Тип клиента взят из последнего снимка с timestamp ≤ cutoff. Для риска дополнительно "
        "требуется дата анкеты ≤ cutoff. «Нет данных» означает отсутствие подходящего значения. "
        "Для методов формат ячейки **VAL all / nonempty · DEV all / nonempty**.",
        "",
        *table(("Сегмент", "Users", "Nonempty", "Доля новых пар", *METHODS, "Oracle история ∪ ppr@20"),
               segment_rows(val, dev)),
    ])
    for dimension in ("Тип клиента", "Риск-профиль"):
        for name, data in (("VAL", val), ("DEV", dev)):
            if dimension not in data["segments"]:
                lines.extend(["", f"{dimension} отсутствует на {name} среди профилей с допустимыми датами."])
    fair = []
    for label, name in (("repeat_pop", "repeat_pop"), ("repeat_pop, до 3 позиций в префиксе", "repeat_pop_cap")):
        v, d = val[name], dev[name]
        fair.append((label, pair(v["ndcg_at_10"], d["ndcg_at_10"]),
                     pair(v["ndcg_at_10_nonempty"], d["ndcg_at_10_nonempty"]),
                     pair(v["popularity_additions"], d["popularity_additions"], "d")))
    pool = choice["pool"]
    v, d = (row["pools"][pool]["20"] for row in (val, dev))
    threshold = [row["pools"]["popularity"]["20"]["recall_new"] for row in (val, dev)]
    dimension, label = choice["dimension"], choice["label"]
    selected_val = val["segments"][dimension][label]
    selected_dev = dev["segments"].get(dimension, {}).get(label)
    lines.extend([
        "",
        "## 5. Repeat_pop с тем же лимитом префикса",
        "",
        "Диагностическая строка сохраняет полураспад 45 дней и берёт до трёх первых "
        "исторических покупок из замороженного ранжирования repeat_pop. Остальные позиции "
        "заполняет популярность с обычным допуском повторов и без дублей в Top-10.",
        "",
        *table(("Строка", "nDCG@10 all", "nDCG@10 nonempty", "Добивки популярностью, позиции"), fair),
        "",
        "## Как выбор VAL выглядит на DEV",
        "",
        f"Выбранный по VAL пул **{labels.get(pool, pool)}@20** даёт oracle all "
        f"**{pair(v['oracle_all'], d['oracle_all'])}**. Recall новых пар "
        f"**{pair(v['recall_new'], d['recall_new'], '.2%')}**, у popularity "
        f"**{pair(*threshold, '.2%')}**. "
        f"Разрыв oracle и repeat_pop в сегменте **{dimension} / {label}** равен "
        f"**{pair(gap(selected_val), gap(selected_dev) if selected_dev and selected_dev['users'] else None)}**. "
        "[Выбор по VAL](llm_setup_proposal.md)",
        "",
        "Для воспроизведения из корня репозитория с данными HW2 и CSV этапов 1–2 установите "
        "`PYTHONHASHSEED=42` и последовательно запустите "
        "`python -B project_final/scripts/run_diagnostics.py val` и "
        "`python -B project_final/scripts/run_diagnostics.py dev`.",
    ])
    return "\n".join(lines) + "\n"
