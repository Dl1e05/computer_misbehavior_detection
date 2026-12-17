# Оценка: fight / dev — 2026-12-01 02:18

Роликов: 414 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-v4-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v4-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 3 | 0 | 5.22 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 3 | 411 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 3 | 5.22 |

Ошибки: пропусков 0, роликов с ложными 3 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-cc619d9570 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/36zWWHlldS8_0.avi` |
| rwf-a1b110a74e | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/dP20avzQAf8_0.avi` |
| rwf-4fadb0ff2d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/o8sEvktx_0.avi` |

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
| rwf-45cd420903 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/DL2gWMZA_0.avi` |
| rwf-8b6ae18cde | cctv | [4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/HVSv9sgz2ZI_2.avi` |
| rwf-d2379fdc3d | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/HVSv9sgz2ZI_3.avi` |
| rwf-cba08f6a22 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/i2sLegg2JPA_1.avi` |
| rwf-452582234b | cctv | [4.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/kMI2JME3Aag_0.avi` |
