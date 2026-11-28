# Оценка: fight / dev — 2026-11-28 14:01

Роликов: 800 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-0.1.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-0.1.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 17 | 0 | 15.3 (на 1.111 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 17 | 783 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 800 | 0.0 | None | 17 | 15.3 |

Ошибки: пропусков 0, роликов с ложными 17 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-5ac2a47c08 | cctv | [2.633] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/0_DzLlklZa0_0.avi` |
| rwf-e5c8a06ce3 | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/4x9VdiCc_0.avi` |
| rwf-03f705cbf5 | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault010_x264_0.avi` |
| rwf-2edd425d23 | cctv | [3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/Assault010_x264_1.avi` |
| rwf-c1a68565bf | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/cqP8OyUh_0.avi` |
| rwf-38ee23a0b8 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/gk0v57Xn_0.avi` |
| rwf-9d5a745736 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/gUYfrLHe_0.avi` |
| rwf-77704e31da | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/JWFfsHEG_0.avi` |
| rwf-f65cffca8f | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/LiCakkNH_0.avi` |
| rwf-9e17178a2d | cctv | [4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/LLo_TXIz5-g_0.avi` |
| rwf-4fadb0ff2d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/o8sEvktx_0.avi` |
| rwf-d105d8b1ed | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/p19HiyCX7EQ_0.avi` |
| rwf-2028dca954 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/UuMYxOYm_0.avi` |
| rwf-e27fb29ee8 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vJDAaUzYOi8_0.avi` |
| rwf-41475bc940 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/vnUS5WN7_0.avi` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 58 | 0 | 52.2 (на 1.111 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 58 | 742 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 800 | 0.0 | None | 58 | 52.2 |

Ошибки: пропусков 0, роликов с ложными 58 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-4b8da558f5 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/0H2s9UJcNJ0_0.avi` |
| rwf-8e60e696d8 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/0TP13Nyn_0.avi` |
| rwf-486746fa56 | cctv | [3.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/18xQQOv5_0.avi` |
| rwf-798b8f5936 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/1tU4kxa51vw_1.avi` |
| rwf-ee6a74c7fb | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_0.avi` |
| rwf-4f390d18c7 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_1.avi` |
| rwf-427ef9683d | cctv | [2.633] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3CQi0ZCCHvc_2.avi` |
| rwf-55ff32b31a | cctv | [3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3Edebh8P_0.avi` |
| rwf-61943f4d5e | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3HCpeji1_0.avi` |
| rwf-9f40d0d99f | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/4grE6XdY_0.avi` |
| rwf-9d9c5cb5cc | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/7KXPekwe_0.avi` |
| rwf-6fbfc365b7 | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/8pKKdS7rhXo_0.avi` |
| rwf-325977232a | cctv | [3.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/_wVuRdfDHbE_0.avi` |
| rwf-014f395329 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/a7gBQaAFEtw_0.avi` |
| rwf-76fc91010a | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/a7gBQaAFEtw_1.avi` |
