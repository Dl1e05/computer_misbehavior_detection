# Оценка: fight / dev — 2026-11-28 14:08

Роликов: 414 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-0.1.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-0.1.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 10 | 0 | 17.39 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 10 | 404 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 10 | 17.39 |

Ошибки: пропусков 0, роликов с ложными 10 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-03f705cbf5 | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault010_x264_0.avi` |
| rwf-2edd425d23 | cctv | [3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault010_x264_1.avi` |
| rwf-38ee23a0b8 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/gk0v57Xn_0.avi` |
| rwf-9d5a745736 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/gUYfrLHe_0.avi` |
| rwf-d105d8b1ed | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/p19HiyCX7EQ_0.avi` |
| rwf-2028dca954 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/UuMYxOYm_0.avi` |
| rwf-e27fb29ee8 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vJDAaUzYOi8_0.avi` |
| rwf-41475bc940 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vnUS5WN7_0.avi` |
| rwf-47fd1b01e9 | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/X0fP5VQMrbg_0.avi` |
| rwf-6c695abd3a | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/xKq3hlefCUI_0.avi` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 30 | 0 | 52.17 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 30 | 384 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 30 | 52.17 |

Ошибки: пропусков 0, роликов с ложными 30 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-8e60e696d8 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/0TP13Nyn_0.avi` |
| rwf-ee6a74c7fb | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_0.avi` |
| rwf-4f390d18c7 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_1.avi` |
| rwf-427ef9683d | cctv | [2.633] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_2.avi` |
| rwf-61943f4d5e | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3HCpeji1_0.avi` |
| rwf-6fbfc365b7 | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/8pKKdS7rhXo_0.avi` |
| rwf-014f395329 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/a7gBQaAFEtw_0.avi` |
| rwf-76fc91010a | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/a7gBQaAFEtw_1.avi` |
| rwf-c60a0662e6 | cctv | [3.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/a7gBQaAFEtw_3.avi` |
| rwf-27d5cf5c77 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault005_x264_0.avi` |
| rwf-6836a89bb5 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault005_x264_1.avi` |
| rwf-fb2065b9d7 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/B6DO4tXb_0.avi` |
| rwf-45cd420903 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/DL2gWMZA_0.avi` |
| rwf-01ec711bfc | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/e4U3gEDEB58_0.avi` |
| rwf-f6f6fb48a8 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/eF5S8iGLAm4_1.avi` |
