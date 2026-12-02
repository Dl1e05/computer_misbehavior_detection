# Артефакты ML-модуля (ТЗ 5.3)

| Артефакт ТЗ 5.3 | Где | Как пересобрать |
|---|---|---|
| Веса и конфигурация | [`weights_and_config.md`](weights_and_config.md) | `python scripts/export_config_report.py` |
| Отчёт об обучении (для базы — о данных и метриках) | [`data_report.md`](data_report.md) — данные, split, лицензии; [`eval/BASELINE.md`](eval/BASELINE.md) — метрики базы и разбор ошибок; [`eval/FIRE_V1.md`](eval/FIRE_V1.md) — первая модель огня/дыма; [`eval/FIRE_V2.md`](eval/FIRE_V2.md) — v2 с фоном из CCTV; [`eval/FIRE_V3.md`](eval/FIRE_V3.md) — v3 (огонь в помещениях) и выбор финальной; [`eval/FIRE_V4.md`](eval/FIRE_V4.md) — проверка утечки, v4 (FASDD, отклонена) и test v3 FIRESENSE;  [`eval/FIRE_V5.md`](eval/FIRE_V5.md) — огонь в помещениях: Home Fire (v5) и трудные негативы (v6), обе отклонены; [`eval/FIRE_V7.md`](eval/FIRE_V7.md) — v7: трудные негативы из зданий (MEVA, CC BY 4.0), отклонена; итог серии v4–v7; [`eval/FIRE_NEXT.md`](eval/FIRE_NEXT.md) — что можно сделать с огнём дальше; [`../weights/fire/1.0.0/MODEL_CARD.md`](../weights/fire/1.0.0/MODEL_CARD.md) — model card огня/дыма 1.0.0 с test; [`eval/FALL_TUNING.md`](eval/FALL_TUNING.md) — настройка падения на dev; [`eval/PACK_A.md`](eval/PACK_A.md) — новые правила (шаг 11) и их ложные в час; [`eval/PACK_B.md`](eval/PACK_B.md) — оставленный предмет и «забрал другой»; [`eval/PACK_D.md`](eval/PACK_D.md) — изменение охраняемого объекта; `eval/*.md|json` — отдельные прогоны | `python scripts/make_splits.py`, `python scripts/eval_events.py --task …` |
| Отчёт по скорости | [`bench/SUMMARY.md`](bench/SUMMARY.md), `bench/*.csv` | `python scripts/load_test.py` (на 4060 Laptop и 3080) |
| Примеры событий | [`../examples/events/`](../examples/events/) — JSON Schema, валидные и невалидные сообщения | `python scripts/export_contract.py` |

Дополнительно: [`faces/lfw_calibration.json`](faces/lfw_calibration.json) — проверка сервиса лиц на LFW
(не рабочий порог: он подбирается на добровольцах, M6).

Правило ТЗ 14.2: здесь только **измеренное**. Предполагаемая точность как достигнутая не пишется.
`eval/test_runs.csv` — журнал запусков на замороженном test (каждый запуск виден).
