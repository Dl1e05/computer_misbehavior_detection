# Оценка: fight / dev — 2026-11-29 15:17

Роликов: 414 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-0.3.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-0.3.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 5 | 0 | 8.7 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 5 | 409 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 5 | 8.7 |

Ошибки: пропусков 0, роликов с ложными 5 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-cc619d9570 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/36zWWHlldS8_0.avi` |
| rwf-fa98d05bf5 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/MOST Shocking CCTV footage (_TwPzPRK7dc)_1.avi` |
| rwf-4fadb0ff2d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/o8sEvktx_0.avi` |
| rwf-2028dca954 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/UuMYxOYm_0.avi` |
| rwf-47fd1b01e9 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/X0fP5VQMrbg_0.avi` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 5 | 0 | 8.7 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 5 | 409 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 5 | 8.7 |

Ошибки: пропусков 0, роликов с ложными 5 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-427ef9683d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_2.avi` |
| rwf-1dce57d821 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/5RayT2Vy0EA_2.avi` |
| rwf-1ce6d72559 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/_q5Nwh4Z6ao_0.avi` |
| rwf-cba08f6a22 | cctv | [3.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/i2sLegg2JPA_1.avi` |
| rwf-af37442738 | cctv | [4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/VYWWsld6ibI_0.avi` |
