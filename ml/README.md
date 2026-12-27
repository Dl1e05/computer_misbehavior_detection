# ML-модуль видеоаналитики

Читает видео камер, находит людей и происшествия и отправляет в Backend события (MQTT, JSON). Видео, статусы
инцидентов и поиск по Базе лиц — не здесь.

## Что работает

| Событие | Чем | Статус |
|---|---|---|
| Драка | скелеты → видео-модель, `fight-m2m3-1.0.0` | в BE |
| Падение | правило по позе, 1.0 | в BE |
| Огонь | YOLO26n, `fire-yolo26n-1.0.0` | в BE; не заменяет пожарную сигнализацию |
| Вход в зону | геометрия, зоны рисует администратор | в BE |
| Дым, саботаж камеры, лежит без движения, бег, оставленный предмет, предмет забрал другой | `backend_rules_next` в `configs/cameras.yaml` | только журнал `data/next_events.jsonl`, пока тип не принят BE |
| Лица участников подтверждённого события | InsightFace buffalo_l | вектор уходит в BE, ищет BE — [docs/faces_guide.md](docs/faces_guide.md) |

## Запуск

```powershell
docker compose --profile ml up -d --build      # из корня репозитория: вся система с узлом ML на NVIDIA
```

Без Docker (Python 3.13, из папки `ml`):

```powershell
py -3.13 -m venv .venv; .venv\Scripts\activate
pip install -r requirements.txt
python scripts\check_env.py                    # видна ли видеокарта, грузятся ли модели
python scripts\run_node.py                     # узел: камеры из BE, нужен ml\.env (шаблон .env.example)
python -m pytest                               # тесты; GPU не нужен
```

Веса (`weights/`) и данные (`data/`) в git не лежат.

## Где что

- `configs/app.yaml` — модели, MQTT, лица; `configs/cameras.yaml` — правила и пороги.
- `src/vision/` — чтение видео, модели, правила, лица, события; `scripts/` — запуск, оценка, данные; `training/` — обучение.
- `reports/` — метрики и замеры; `weights/*/1.0.0/MODEL_CARD.md` — карточки моделей; `docs/SOURCES.txt` — источники данных.
- Новое правило — файл в `src/vision/rules/` с `@register("имя")` и строка в `cameras.yaml`.

## Лицензии

Ultralytics и веса YOLO26 — AGPL-3.0. Веса buffalo_l — только некоммерческие исследования. Веса огня и драки обучены в том
числе на RWF-2000: не публиковать. Для диплома подходит, для коммерческого внедрения — нет.
