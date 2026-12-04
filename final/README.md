# FAR-Trans Ranker. Этап 1

[Воспроизводимость HW2](REPRO_CHECK.md) · [Dev-протокол](DEV_PROTOCOL.md) · [Результаты бейзлайнов](results/baselines.md)

## Воспроизведение

В командном checkout исходные файлы берутся из соседнего личного checkout RecSys-LLMs. Для другого расположения задайте FAR_TRANS_HW2_ROOT абсолютным путём к project_group_2module. SHA-256 исходных файлов сверяется с зафиксированным протоколом.

Запускайте из корня командного репозитория с Python 3.11 или новее. Прогон выполнен на Python 3.13.9 в Windows. Скрипт использует стандартную библиотеку.

По умолчанию нужен локальный `project_group_2module/data/hw2/inputs/starter_used_in_colab.py` и четыре исходных CSV в `project_group_2module/data/hw2/temporal/raw/`. Хеши и ревизия стартера указаны в [DEV_PROTOCOL.md](DEV_PROTOCOL.md). Для других путей передайте `--starter <файл>` и `--data-dir <папка>` в команды `repro`, `freeze` и `run`. Скрипт сверяет SHA-256 входов с HW2 перед каждым из этих шагов.

Выполняйте команды по порядку. При ненулевом коде выхода остановитесь на соответствующем шаге. Команда `repro` сверяет оба средних nDCG@10 с HW2 и записывает итог в `REPRO_CHECK.md`.

```powershell
python -B final/run_baselines.py repro
python -B final/run_baselines.py freeze
python -B final/run_baselines.py run
python -B final/run_baselines.py report
```

В локальной среде вместо `python` можно использовать
`& ../RecSys-LLMs/project_group_2module/.venv-hw2-ranker/Scripts/python.exe`.

`freeze` строит `users_val.txt`, `users_dev.txt` и `DEV_PROTOCOL.json` из подтверждённого HW2-прогона и исходных CSV. `run` передаёт замороженные списки стартеру через `--users-file` и запускает каждое окно с `--candidate-count 50`. Для subprocess установлен `PYTHONHASHSEED=42`.

Результаты находятся в [outputs/val/baselines/](outputs/val/baselines/) и [outputs/dev/baselines/](outputs/dev/baselines/). В Git сохранены `protocol.json`, `metrics.json` с полной точностью и `runtime.json` для каждого окна. Стартер также формирует локальные `contexts.jsonl`, `predictions.csv` и `per_user.csv`. `report` строит [baselines.md](results/baselines.md) по сохранённым метрикам и времени вызова стартера на каждое окно.

## Этап 2. Классические рекомендеры

[Сравнение на DEV и сетка VAL](results/classical.md) · [Параметры до запуска](CLASSICAL_GRID.json) · [Проверки CSV](results/classical_validation.json)

Запускайте из корня репозитория. Для этапа 2 использованы NumPy 2.3.5, SciPy 1.16.3 и CPU ALS из [implicit 0.7.3](https://pypi.org/project/implicit/0.7.3/).

```powershell
python -m pip install numpy==2.3.5 scipy==1.16.3 threadpoolctl implicit==0.7.3
$env:PYTHONHASHSEED = '42'
python -B final/scripts/run_classical.py val
python -B final/scripts/run_classical.py dev
python -B final/scripts/report_classical.py
python -B final/scripts/validate_predictions.py dev final/outputs/dev/repeat_pop/predictions.csv --method repeat_pop
```

Для отчёта нужны сохранённые стартером `predictions.csv` в обоих окнах и `per_user.csv` на DEV. Если этих локальных файлов этапа 1 нет, перед сборкой отчёта выполните `python -B final/run_baselines.py run` с замороженными списками пользователей.

`val` сохраняет все оценки сетки и выбранные параметры в [classical_val_grid.json](results/classical_val_grid.json), а для каждого метода записывает CSV победившей конфигурации. `dev` загружает эти параметры и выполняет один fit и один прогон на метод по своему cutoff. Seed 42 используется для ALS и парного bootstrap.

- `itemknn` считает cosine по частотам событий. Score кандидата суммирует близости к активам из истории с весом по частоте событий выбранного типа. Соседство актива с самим собой исключается.
- `assoc_rules` учитывает число покупателей пары. Правило имеет вес `confidence × (1 − w + w × lift)`, где `w` — `lift_weight`. Веса суммируются по уникальным историческим покупкам пользователя.
- `als` обучается на Buy с confidence `1 + alpha × count`. `ppr` использует бинарные рёбра Buy, нормированные исходящие переходы и рестарт в исходного пользователя.
- `repeat_pop` сортирует покупки по частоте с экспоненциальным затуханием от даты последней покупки. Два гибрида резервируют до трёх позиций под такие повторы и продолжают ранжирование выбранной на VAL базовой моделью.
- Для недостающих позиций используется популярность стартера по числу исторических покупателей. Показанные ранее ISIN не добавляются повторно в тот же top-10. При равенстве score используется порядок ISIN.

## Пулы ДЗ9 и командная версия v2

[Сверка ДЗ9](results/HW9_REPRO.md) · [Решение v2](results/TEAM_DECISION_V2.md) · [Итог DEV](results/DEV_RESULTS.md)

Дополнительно нужны scikit-learn и transformers. Воспроизведение выполнено с версиями 1.7.2 и 4.57.6. Подготовьте локальные файлы `tokenizer.json`, `tokenizer_config.json` и `config.json` [закреплённой ревизии Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/tree/97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3) в `final/.local/qwen-tokenizer` или передайте каталог через `--tokenizer`. Для полной сверки всех позиций передайте полученный от Алины июньский `tfidf_top20.csv` через `--tfidf-export`. Без этого файла воспроизводятся метрики июньского среза.

```powershell
$env:PYTHONHASHSEED = '42'
python -B final/scripts/hw9_repro.py
python -B final/scripts/hw9_extend.py val
python -B final/scripts/hw9_extend.py dev
```
