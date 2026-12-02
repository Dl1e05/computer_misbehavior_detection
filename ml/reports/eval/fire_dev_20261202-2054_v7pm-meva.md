# Оценка: fire / dev — 2026-12-02 20:54

Роликов: 32 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05, "person_mask": true}, "smoke": {"person_mask": true}}`
Модели: `ml-0.1.0/fire-yolo26n-v7-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v7-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 1 | 0 | 0.37 (на 2.667 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 1 | 31 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 32 | 0.0 | None | 1 | 0.37 |
| indoor | 24 | None | None | 0 | 0.0 |
| meva | 32 | 0.0 | None | 1 | 0.37 |
| outdoor | 8 | 0.0 | None | 1 | 1.5 |

Ошибки: пропусков 0, роликов с ложными 1 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| meva-2018-03-07.11-25-06.bus.g340 | cctv;meva;outdoor | [201.0] | `data/raw/meva/dev/2018-03-07.11-25-06.bus.G340.mp4` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| None | None | None | 0 | 0 | 0 | 0 | 0.0 (на 2.667 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 0 | 32 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 32 | None | None | 0 | 0.0 |
| indoor | 24 | None | None | 0 | 0.0 |
| meva | 32 | None | None | 0 | 0.0 |
| outdoor | 8 | None | None | 0 | 0.0 |

Ошибки: пропусков 0, роликов с ложными 0 (полный список — в .json).
