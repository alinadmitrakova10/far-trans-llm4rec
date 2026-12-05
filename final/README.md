# FAR-Trans Ranker. Этап 1

[Воспроизводимость HW2](REPRO_CHECK.md) · [Dev-протокол](DEV_PROTOCOL.md) · [Эталоны VAL и DEV](results/REFERENCE_METRICS.json) · [Отчёты участниц](results/MEMBER_RESULTS.md)

## Воспроизведение

Используйте **Python ровно 3.13.9** и `PYTHONHASHSEED=42`. Совпадение хеша протокола подтверждает входы, когорту и настройки. Совпадение выдачи проверяется отдельно. В аудите на Python 3.11.15 хеш протокола DEV совпал, а CBF изменил 249 позиций у 51 пользователя. [Аудит](team_members/uliana/audit/AUDIT.md)

По умолчанию используются `final/inputs/hw2/SOURCES.json`, `final/inputs/hw2/JUNE_RESULTS.json` и `final/inputs/starter_used_in_colab.py`. Для четырёх CSV FAR-Trans передайте `--data-dir`. Без флага скрипты ищут CSV в `data/hw2/temporal/raw` внутри `project_group_2module` в командном клоне или соседнем `RecSys-LLMs`. При заданном `FAR_TRANS_HW2_ROOT` скрипты используют внешний корень `project_group_2module` с `hw2/{SOURCES,JUNE_RESULTS}.json`, `data/hw2/inputs/starter_used_in_colab.py` и `data/hw2/temporal/raw`. Флаги `--starter` и `--data-dir` переопределяют пути к стартеру и CSV. [SHA‑256 и ссылки на исходные JSON из `815bcfe`](inputs/MANIFEST.json)

Если стартер нужно восстановить вручную, скачайте файл ревизии `08d4e7343f65dc1ffe11113d11b497c74d163d4c`, проверьте исходный SHA‑256 `c19b21adeb824737d09835fb5b8818e2d310fee83e5af909eaf8897ea1705b24` и добавьте в конец ровно один байт LF (`0a`). Итоговый SHA‑256 — `bf6b7c0b0b271e057e82547eff23738e65bc9cdbb626703d13d1801ff99aab80`. Готовый файл уже лежит в `final/inputs/`. [Закреплённый файл преподавателя](https://raw.githubusercontent.com/dryjins/RecSys-LLMs/08d4e7343f65dc1ffe11113d11b497c74d163d4c/project/far-trans/starter.py)

Команды `repro/freeze/run/report`, `run_classical.py` и `run_stage5.py` пишут внутрь `final/`, включая сохранённые протоколы, списки и отчёты. Запускайте их в отдельном worktree с LF, чтобы сохранить байтовые хеши входов и исходные результаты. Следующий блок воспроизводит этап 1 и командный DEV cap10. При ненулевом коде выхода остановитесь на текущем шаге.

```powershell
git -c core.autocrlf=false worktree add --detach ../far-trans-repro HEAD
Set-Location ../far-trans-repro
$data = 'C:\path\to\FAR-Trans'
$env:PYTHONHASHSEED = '42'
python -m pip install -r final/requirements.txt
python -B final/run_baselines.py repro --data-dir $data
python -B final/run_baselines.py freeze --data-dir $data
python -B final/run_baselines.py run --data-dir $data
python -B final/run_baselines.py report
python -B final/scripts/run_stage5.py dev --data-dir $data
```

`run_stage5.py dev` читает существующий `stage5_val_lock.json` и пишет командную выдачу в `final/outputs/dev/repeat_ppr_cap/predictions.csv`. Команда `run_classical.py dev` считает методы этапа 2. Cap10 строится этапом 5, без повторного подбора на VAL.

`freeze` строит `users_val.txt`, `users_dev.txt` и `DEV_PROTOCOL.json` из подтверждённого HW2-прогона и исходных CSV. `run` передаёт замороженные списки стартеру через `--users-file` и запускает каждое окно с `--candidate-count 50`. Для subprocess установлен `PYTHONHASHSEED=42`.

Результаты находятся в [outputs/val/baselines/](outputs/val/baselines/) и [outputs/dev/baselines/](outputs/dev/baselines/). В Git сохранены `protocol.json`, `metrics.json` с полной точностью и `runtime.json` для каждого окна. Стартер также формирует локальные `contexts.jsonl`, `predictions.csv` и `per_user.csv`. `report` строит [baselines.md](results/baselines.md) по сохранённым метрикам и времени вызова стартера на каждое окно.

### Численная среда и сверка файлов

`final/requirements.txt` закрепляет проверенные в аудите NumPy 2.3.5, SciPy 1.16.3, threadpoolctl **3.8.0** и implicit 0.7.3. Закреплённые версии пакетов не фиксируют сборку BLAS. Сборки одной версии NumPy могут использовать OpenBLAS, Intel MKL или Apple Accelerate. Все 20 000 строк командной DEV-выдачи с PageRank-добивкой совпали на Intel MKL (холостые прогоны Windows) и Apple Accelerate (повторный аудит Ульяны на macOS). Сборка NumPy 2.3.5 с OpenBLAS для macOS 11 arm64 дала другой Top‑10 PPR у 1 997 пользователей каждого окна по сравнению со сборкой с Accelerate для macOS 14+ arm64. [Аудит BLAS](team_members/uliana/audit/evidence/environment_checks.json) · [Повторная проверка](team_members/uliana/audit/README_RECHECK.md)

Референсная среда сдачи — Windows 10 (19045) AMD64, CPython 3.13.9, NumPy/SciPy из Anaconda, Intel MKL 2025.0 и Intel OpenMP. Первичные замеры выполнены с threadpoolctl 3.5.0, без implicit. Повторная сверка на той же сборке MKL прошла с threadpoolctl 3.8.0 и implicit 0.7.3. Предупреждение о другой BLAS не прерывает запуск. На Mac с Accelerate оно сработало при полном совпадении DEV. Для проверки прогоните валидатор и сравните SHA‑256 соответствующего файла с таблицей ниже. [Снимок среды](submission/reference_environment.json)

[REFERENCE_METRICS.json](results/REFERENCE_METRICS.json) хранит полные nDCG@10 и SHA‑256. Для остальных опубликованных CSV хеш относится к байтам Git. Для бейзлайнов экспортируйте строки каждого метода в отдельный UTF‑8 CSV с LF, сохранив заголовок и порядок. DEV-хеши совпали с независимым аудитом.

| Файл | Окно | `method` | Как хешировать | SHA‑256 |
| --- | --- | --- | --- | --- |
| `final/outputs/dev/repeat_ppr_cap/predictions.csv` | DEV | `repeat_ppr_cap` | После замены CRLF → LF | `24e14ca7c4d5a71da360718f580a4e283fe8cab6c406dd1409b29a1a64604457` |
| `final/outputs/val/repeat_ppr_cap/predictions.csv` | VAL | `repeat_ppr_cap` | После замены CRLF → LF | `21585da1fe616647a41637947359d774d6ce9ccd51f1fd37cafb7198748c9530` |
| Файл от `make_predictions.py` | DEV | `repeat_ppr_cap10` | Исходные байты LF | `bfe65103c332d79d2a30e344a65b83d4a4c880388edb70ae68a88bf1f5088ad8` |
| Файл от `make_predictions.py` | VAL | `repeat_ppr_cap10` | Исходные байты LF | `022d000725480e878d671cccce022d65eac3e9863bd5fabbc705d984ec7c9350` |

```sh
python -c "import hashlib,sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes().replace(b'\r\n',b'\n')).hexdigest())" final/outputs/dev/repeat_ppr_cap/predictions.csv
python -c "import hashlib,sys; from pathlib import Path; print(hashlib.sha256(Path(sys.argv[1]).read_bytes()).hexdigest())" local-run/predictions.csv
```

Хеши двух файлов различаются из-за значения `method`. Для прямой сверки между ними сравните последовательности `user_id,rank,ISIN`, сохранив исходный порядок строк. Команды хеширования читают файлы без записи.

### Конвейер сдачи и внешний валидатор

```powershell
python -B final/submission/make_predictions.py --data-dir $data --protocol final/DEV_PROTOCOL.json --users final/users_dev.txt --out local-run/predictions.csv
python -B final/scripts/validate_predictions.py external local-run/predictions.csv --data-dir $data --protocol final/DEV_PROTOCOL.json --users final/users_dev.txt --method repeat_ppr_cap10
```

Для внешнего окна передайте вместо командных файлов его `protocol.json` и `users.txt`. Режим `external` проверяет когорту, eligibility и все ранги. `run_meta.json` сохраняет сведения о BLAS и флаг совпадения с референсом. При различии скрипт печатает предупреждение. [Инструкции по сдаче](submission/README.md)

## Этап 2. Классические рекомендеры

[Сравнение на DEV и сетка VAL](results/classical.md) · [Параметры до запуска](CLASSICAL_GRID.json) · [Проверки CSV](results/classical_validation.json)

Запускайте из корня отдельного worktree. Для CPU ALS используется implicit 0.7.3.

```powershell
python -m pip install -r final/requirements.txt
$env:PYTHONHASHSEED = '42'
python -B final/scripts/run_classical.py val --data-dir $data
python -B final/scripts/run_classical.py dev --data-dir $data
python -B final/scripts/report_classical.py --data-dir $data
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
