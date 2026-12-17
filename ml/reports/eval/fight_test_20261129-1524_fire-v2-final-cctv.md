# Оценка: fight / test — 2026-11-29 15:24

Роликов: 200 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-0.2.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-0.2.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| None | None | None | 0 | 0 | 0 | 0 | 0.0 (на 0.278 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 0 | 200 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 200 | None | None | 0 | 0.0 |

Ошибки: пропусков 0, роликов с ложными 0 (полный список — в .json).

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 6 | 0 | 21.6 (на 0.278 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 6 | 194 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 200 | 0.0 | None | 6 | 21.6 |

Ошибки: пропусков 0, роликов с ложными 6 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-06801ca8f5 | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/etyiEs3j8x8_0.avi` |
| rwf-0ec3c9ae7e | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/etyiEs3j8x8_1.avi` |
| rwf-97f39a439f | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/I3rTHE3L_0.avi` |
| rwf-df9ea76819 | cctv | [4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/mwuiYEBdkJs_0.avi` |
| rwf-b17337b3bd | cctv | [3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/mwuiYEBdkJs_1.avi` |
| rwf-b6bbf8c8eb | cctv | [3.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/NW4ndzCa_0.avi` |
