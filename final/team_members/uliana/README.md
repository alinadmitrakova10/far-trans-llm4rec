# FAR-Trans · Эмбеддинги активов · Team 5

Эксперимент сравнивает Qwen3-Embedding-0.6B (`97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`) и TF-IDF. Один текст на актив содержит четыре поля из ДЗ9: `assetCategory`, `assetSubCategory`, `sector`, `industry`. Берётся последний день метаданных строго до cutoff. Если на эту дату есть несколько разных значений одного поля, используется `[MISSING]`, как в ДЗ9. Отбор eligible assets, Buy-история, truth и nDCG@10 получены из стартера.

Обе модели ранжируют весь доступный каталог по косинусу с нормированным профилем из уникальных исторических Buy-активов. При равном score после округления до 12 знаков предпочтение получают активы с большим числом исторических покупателей, затем по ISIN. Файл [GRID.json](GRID.json) зафиксирован до запуска. Сетка выбирает один общий режим взвешивания истории для двух энкодеров. Для самостоятельного метода и для добивок используются отдельные выборы по VAL. Веса Qwen заморожены.

У гибридов префикс в точности взят из командного Top-10 `repeat_ppr_cap`. Новые активы отсутствуют в Buy-истории и могут быть в Sell-истории. Top-10 контроля взят из командной выдачи. Позиции 11–20 восстановлены за счёт продолжения порядка PPR с замороженными параметрами и добивкой популярностью. Число расхождений при локальной регенерации первых 10 позиций описано в метриках контроля.

## Воспроизведение

Нужны Python 3.11, четыре распакованных CSV из FAR-Trans, архив `team5_alina_t4_protocol_check.zip` для июньской сверки и локальная копия закреплённых весов. На macOS arm64:

```bash
exp=final/team_members/uliana
python -m pip install -r "$exp/requirements-macos-arm64.lock.txt"
export PYTHONHASHSEED=42
python "$exp/run.py" june --data-dir "$FAR_TRANS_DATA" --output "$RUN_DIR" \
  --june-bundle "$HW9_BUNDLE" --model-dir "$QWEN_SNAPSHOT"
python "$exp/run.py" val --data-dir "$FAR_TRANS_DATA" --output "$RUN_DIR" --model-dir "$QWEN_SNAPSHOT"
python "$exp/run.py" dev --data-dir "$FAR_TRANS_DATA" --output "$RUN_DIR" --model-dir "$QWEN_SNAPSHOT"
```

Вместо `--model-dir` можно передать `--allow-download`. `RUN_DIR` должен быть новым для всей последовательности. Скрипт проверяет SHA-256 исходных CSV, стартера и файлов Qwen. VAL требует успешной июньской сверки, DEV также требует замороженный [VAL-выбор](results/val/selection.json). Датасет и веса хранятся вне репозитория.

Для каждого метода `predictions.csv` содержит только Top-10 и проходит командный валидатор для VAL/DEV. `per_user.csv` содержит nDCG, размеры truth и счётчики попаданий из Top-20. Recall считается по уникальным парам user–ISIN в окне. `metrics.json` хранит знаменатели и числители, замеры и статус валидатора. `fit_seconds` включает построение представления и подготовку профиля, `embedding_seconds` для Qwen включает токенизацию и инференс, `recommend_seconds` включает ранжирование до Top-20. Перестановки переиспользуют эмбеддинги. Журнал каждой перестановки лежит в `donors.csv`.

[Командный аудит](AUDIT.md) · [Июньская сверка](results/june/summary.json) · [VAL](results/val/summary.json) · [DEV](results/dev/summary.json)
