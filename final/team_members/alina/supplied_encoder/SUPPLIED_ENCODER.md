# Supplied Encoder Jin на FAR-Trans · Team 5 AVITO

## Протокол

Взяли [Encoder Jin](https://github.com/dryjins/RecSys-LLMs/blob/86df0e8e84b1f37eb092a47295014d717fe41f50/project/far-trans-llm/encoder.py) и его [инструкцию запуска](https://github.com/dryjins/RecSys-LLMs/blob/86df0e8e84b1f37eb092a47295014d717fe41f50/project/far-trans-llm/README.md) в коммите `86df0e8e84b1f37eb092a47295014d717fe41f50`. Модель [Qwen/Qwen3-1.7B, ревизия 70d244c](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e). Модель перефразирует карточки активов. Encoder объединяет TF-IDF исходной карточки и TF-IDF перефразировки, а его контроль использует TF-IDF исходной карточки. Оба считают косинусную близость к профилю прошлых покупок и ранжируют все допустимые активы. `candidate-count=50` относится к контексту starter. Повторы разрешены.

На бесплатной Tesla T4 используем FP16 и `--on-invalid fallback`. При пустом ответе или ответе длиннее 40 слов Jin возвращает исходный текст. Обёртка добавляет фиксированный список клиентов и заменяет BF16 на FP16 в CUDA-runtime. Подбор параметров не проводили. На учебном примере Jin за 1–30 июня, 100 клиентов, исходный и адаптированный код дали побайтово одинаковые промпты, рекомендации и метрики при одинаковых фиксированных ответах, включая 162 случая fallback. Это проверка обёртки; генерация Qwen идёт отдельным прогоном. [Машиночитаемый результат проверки](teaching_equivalence.json).

Сверяем хеши и состав групп с [замороженным протоколом команды](../../../DEV_PROTOCOL.json). VAL начинается 1 мая 2021, DEV — 1 июля 2021. Горизонт 60 дней, 2 000 клиентов в каждом окне. Покупатели в окне: 426 на VAL и 310 на DEV. Метрика all включает нули у клиентов без покупок. Nonempty усредняет оценки только по покупателям.

## Результаты

| Метод | VAL all | VAL nonempty | DEV all | DEV nonempty |
|---|---:|---:|---:|---:|
| Supplied Encoder Jin | ожидается | ожидается | ожидается | ожидается |
| Original-text TF-IDF Jin | 0.099152 | 0.465504 | 0.070264 | 0.453316 |
| Alina Qwen3-Embedding-0.6B user-kNN | 0.089824 | 0.421707 | 0.062027 | 0.400173 |
| Alina TF-IDF user-kNN | 0.088747 | 0.416653 | 0.064531 | 0.416330 |
| `repeat_ppr_cap10` | 0.117985 | 0.553918 | 0.085828 | 0.553732 |

Контроль пересчитан на CPU исходными функциями Jin. Валидатор Team 5 подтвердил по 20 000 строк на каждое окно. Артефакты контроля: [VAL](control_cpu/val), [DEV](control_cpu/dev). Для прежних методов сверены все ID клиентов и количество релевантных активов по каждому клиенту. [Результаты Алины](https://github.com/alinadmitrakova10/far-trans-llm4rec/blob/775b4fb69e60f260fb1cf421e0f88a7445f0d3e8/final/team_members/alina/RESULTS.md), [командный baseline](../../../outputs/dev/repeat_ppr_cap/metrics.json).

Парные разницы будут рассчитаны по 1 000 bootstrap-выборкам пользователей с seed 42. Основное сравнение изолирует вклад перефразирования. Сравнение с Alina Qwen user-kNN меняет весь пайплайн. Официальное окно AVITO пока ожидает отдельного прогона.

## Статус GPU

Первый прогон на Tesla T4 записал 603 уникальные генерации и был прерван Colab. Повторное подключение выделило новую среду без прежнего временного кэша. Повторный прогон упёрся в оперативную память после запуска дополнительных генераторов. Запасной блокнот запускает один исходный генератор и позволяет выгружать контрольные точки. Ранжирование supplied Encoder, его парные интервалы и окончательные количества fallback ждут полного прогона.

## Воспроизведение

Запустить из корня репозитория с открытым датасетом [FAR-Trans](https://researchdata.gla.ac.uk/1658/) и NVIDIA T4. Для проверки обёртки на CPU добавьте `--mode teaching`.

```bash
python final/team_members/alina/supplied_encoder/run_supplied.py \
  --repo . --data /path/to/FAR-Trans --out /path/to/new-output
```

[Основной блокнот Colab](https://colab.research.google.com/drive/15qRoBeOLYiBXOyXwq0zZBmTbJbLmHJYc), [блокнот с контрольными точками](https://colab.research.google.com/drive/18x--1O_sqZPXwAvVpnOUDjtkRajROBtN).
