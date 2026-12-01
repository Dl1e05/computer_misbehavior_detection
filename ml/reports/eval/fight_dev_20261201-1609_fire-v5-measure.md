# Оценка: fight / dev — 2026-12-01 16:09

Роликов: 414 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-v5-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v5-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 9 | 0 | 15.65 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 9 | 405 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 9 | 15.65 |

Ошибки: пропусков 0, роликов с ложными 9 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-cc619d9570 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/36zWWHlldS8_0.avi` |
| rwf-ffddd2b08a | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/aQysMqg0K7M_0.avi` |
| rwf-a10818f061 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/aQysMqg0K7M_2.avi` |
| rwf-7f8c55aff6 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/aQysMqg0K7M_3.avi` |
| rwf-3cfc12ee8e | cctv | [4.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/jILBnY3lB2Q_1.avi` |
| rwf-dc5521e2c4 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/jILBnY3lB2Q_2.avi` |
| rwf-bd52d1c3fe | cctv | [3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/jILBnY3lB2Q_3.avi` |
| rwf-4fadb0ff2d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/o8sEvktx_0.avi` |
| rwf-47fd1b01e9 | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/X0fP5VQMrbg_0.avi` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 8 | 0 | 13.91 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 8 | 406 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 8 | 13.91 |

Ошибки: пропусков 0, роликов с ложными 8 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-1dce57d821 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/5RayT2Vy0EA_2.avi` |
| rwf-fb2065b9d7 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/B6DO4tXb_0.avi` |
| rwf-45cd420903 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/DL2gWMZA_0.avi` |
| rwf-c61927a2a2 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/NSdXEN1l_0.avi` |
| rwf-6873b3c4b3 | cctv | [4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/TYX5vuHO_0.avi` |
| rwf-e27fb29ee8 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vJDAaUzYOi8_0.avi` |
| rwf-6016467cb4 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vJDAaUzYOi8_1.avi` |
| rwf-af37442738 | cctv | [3.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/VYWWsld6ibI_0.avi` |
