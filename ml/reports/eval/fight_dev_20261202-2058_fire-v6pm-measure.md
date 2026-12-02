# Оценка: fight / dev — 2026-12-02 20:58

Роликов: 414 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05, "person_mask": true}, "smoke": {"person_mask": true}}`
Модели: `ml-0.1.0/fire-yolo26n-v6-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v6-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 4 | 0 | 6.96 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 4 | 410 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 4 | 6.96 |

Ошибки: пропусков 0, роликов с ложными 4 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-cc619d9570 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/36zWWHlldS8_0.avi` |
| rwf-a10818f061 | cctv | [3.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/aQysMqg0K7M_2.avi` |
| rwf-7f8c55aff6 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/aQysMqg0K7M_3.avi` |
| rwf-4fadb0ff2d | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/o8sEvktx_0.avi` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 2 | 0 | 3.48 (на 0.575 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 2 | 412 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 414 | 0.0 | None | 2 | 3.48 |

Ошибки: пропусков 0, роликов с ложными 2 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-1dce57d821 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/5RayT2Vy0EA_2.avi` |
| rwf-c61927a2a2 | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/NSdXEN1l_0.avi` |
