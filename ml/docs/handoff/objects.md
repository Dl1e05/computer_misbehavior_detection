# Предметы, кражи, порча камеры и вещей (OBJECTS_V1) — состояние на 21.12.2026

Цель: сигнал «проверьте» (не тревога), если чужую вещь унесли, вещь бросили или испортили камеру. Лиц для этих событий не считаем.
Все цифры и правила приёмки — `reports/eval/OBJECTS_V1.md`.

## Что работает, а что только готово

- **В бэкенд по этой теме не уходит ничего:** он эти типы событий ещё не принимает.
- **Подключено 21.12, но выключено** (решение пользователя): детектор предметов yolo26x (вход 1280), `object_taken` 0.2.0,
  `camera_tampering` 0.2.0, `abandoned_object` с порогом 120 с. Настройки — `cameras.yaml`, `backend_rules_next`.
- **Включить:** `next_rules: true` в `app.yaml` или `ML_NEXT_RULES=1`. Включатся все будущие типы сразу (ещё дым, бег, «лежит»), события
  пойдут только в журнал `data/next_events.jsonl`. Пока выключено, yolo26x даже не загружается.
- **`property_taken` («унесли с места»)** — код есть, в настройках только закомментированный пример: test не прошло.
- **`OBJECTS_V1_shared.patch` уже применён 21.12, второй раз не применять.** Проверено: с выключенными правилами события на 4 демо-роликах
  те же, что до патча; с включёнными узел поймал чемодан (MEVA dev) и 4 порчи из 4 на `tamper_test.mp4`.
- **Известная ошибка:** на `tamper_test.mp4` при порче камеры `object_taken` дал 2 лишних события; не разбиралось.

## Цифры

| что | dev | финальный test (один раз) | приёмка |
|---|---|---|---|
| детектор: найдено видимых сумок, высокая камера | 72% (было 10%) | **35%** (было 2%), цель 70% | не прошёл |
| `object_taken`: настоящие кражи | MEVA 1 из 3, YouTube 2 из 19; 0.75 ложных/ч | **2 из 21** (было 0), 0 ложных за 1.33 ч | прошло |
| `property_taken`, все вещи | 19 из 27; 0.75 ложных/ч | 2 из 3; **2.25 ложных/ч** | не прошло |
| `property_taken`, только техника | 6 из 8; 0 ложных | 1 из 1; 0 ложных за 1.4 ч | мало данных |
| `camera_tampering` 0.2.0 | 96% (было 84%) | **144 из 144** (было 110), 0 ложных за 2 ч | прошло |
| порча предметов (`scene_change`) | 0 из 4 | не запускали | — |

Оговорки:
- `object_taken` прошло низкую планку «не меньше 2 и больше старого»: 19 краж из 21 пропущены.
- **Порча камеры 144/144 нарисована** поверх настоящих записей. На настоящих роликах YouTube: dev 5 из 6; старое правило на test — 2 из 7.
- В `property_taken` вещи стёрты из записи программой, это не настоящие кражи.
- Ложные в час посчитаны на 1–3 часах видео. Разметку делал ассистент, человек не перепроверял.

## Что пробовали и не взяли

- **Своё обучение** (`obj_s_v1b`, 20 эпох): на dev 72% видимых сумок, как у готовой yolo26x, но точность по сумкам 0.52 против 0.84.
- **Нарезка кадра 2×2** с yolo26x: 76%, но 198 мс на кадр при пределе 40.
- **Личные сумки в `property_taken`:** хозяева забирают свои вещи, а сумки в руках у очереди дают ложные.
- **`scene_change` для порчи вещей:** порча меняет 11–21% зоны при пороге 25%; с порогом 10% тоже 0 из 4.
- **Видеомодель для краж (R1):** закрыта, подходящих открытых записей нет (`THEFT_R1.md`).

## Что нельзя

- **Test потрачен:** MEVA G421/G423 для предметов; кражи YouTube (19); порча камеры — YouTube (7) и нарисованная на G341/G421/G423/G436.
  На них больше ничего не подбирать и не выдавать повторный прогон за честный test.
- **Dev почти исчерпан:** одна камера G331 и 22 кражи. Подбор по ней уже дал завышенную оценку (72% → 35%).
- **Чистое:** порча предметов YouTube test (9 роликов), бережём для модели ударов; UCF-Crime test по кражам и вандализму.
- `data/processed/objects/pool.json` не пересоздавать: к нему привязана разметка `objects_dev.csv`.
- Ролики YouTube — только для исследования, не публиковать. `FACE_EVENTS` не менять.

## Что дальше и чего ждём

1. **Не считать вещи пропавшими, пока камера испорчена** (2 лишних события, см. выше) — до включения правил.
2. **Записи с камер университета:** 2–3 помещения, вещи на столах, стульях и полу, согласие людей. Без них цель 70% вряд ли достижима.
3. **NTU RGB+D** — заявку подаёт пользователь; нужен для модели ударов (порча вещей).
4. **NWPU Campus** — найден как новый набор: классы Stealing и Snatching bag, 76.6 ГБ, число краж не указано, съёмка на улице кампуса.
   Не скачивали; больше 15 ГБ — только с согласия пользователя.

## Где что лежит (пути от `ml/`)

- Отчёты: `reports/eval/OBJECTS_V1.md`, `THEFT_YT.md`, `THEFT_R1.md`; числа — `objects_recall_*.json`, `objects_rules_*.json` там же.
- Код: `src/vision/inference/objects.py` (детектор), `analytics/objects.py` и `analytics/places.py` (логика), `rules/objects.py`.
- Скрипты: `training/objects/` (обучение, замеры), `training/theft/` (`trace_objects.py` → `replay.py`, `tamper_synth.py`, `taken_synth.py`).
- Веса, не в git: `weights/yolo26x.pt` (113 МБ, в Docker попадают через папку `ml/weights`), `runs/objects/obj_s_v1b/weights/best.pt`. `obj_s_v1` — пустой запуск.
- Данные: `data/processed/objects/` (рамки — `trace/x1280`), `data/raw/meva`, `data/raw/youtube`, разметка `data/annotations/objects_*.csv`, `yt_*.csv`.

```
# из ml/: тесты; правила на dev по готовым рамкам, без видеокарты
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe training/theft/replay.py --tag x1280 --variants training/theft/variants_dev.json --out dev_new
```

Строки для `docs/SOURCES.txt` и `ml/CLAUDE.md` ещё не внесены: текст в отчёте, раздел «Для общих файлов». `training/theft/run_test_v1.sh` больше не запускать.

## Не закоммичено (тема предметов)

- Изменены: `src/vision/analytics/places.py`, `src/vision/inference/objects.py`, `src/vision/rules/objects.py`, `tests/test_objects_training.py`,
  `tests/test_property_taken.py`, `training/objects/{eval_recall,review}.py`, `training/theft/{replay,trace_objects}.py`,
  `data/annotations/objects_dev.csv`, `reports/eval/OBJECTS_V1.md`.
- Новые: `training/objects/visible.py`, `training/theft/run_test_v1.sh`, `training/theft/variants_*.json`,
  `data/annotations/objects_visible_{dev,test}.csv`, `reports/eval/OBJECTS_V1_shared.patch`, `reports/eval/objects_recall_*.json` и
  `objects_rules_*.json`, этот файл.
- Подключение 21.12: `configs/app.yaml`, `configs/cameras.yaml`, `scripts/run_node.py`, `tests/test_node_config.py` (в этих четырёх есть и
  правки других тем), `src/vision/runtime/pipeline.py`, `src/vision/events/{schema,builder}.py`, `scripts/export_contract.py`,
  `examples/events/` (2 файла).
- Свои строки в общих файлах: `reports/eval/test_runs.csv` (3), `reports/experiments.csv` (1).
- Последний полный pytest — 21.12 после подключения, прошли все 409.
