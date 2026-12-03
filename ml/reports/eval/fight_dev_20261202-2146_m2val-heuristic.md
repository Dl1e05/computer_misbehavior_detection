# Оценка: fight / dev — 2026-12-02 21:46

Роликов: 250 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-heur-0.1.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.765 | 0.098 | 0.173 | 13 | 120 | 4 | 0 | 24.62 (на 0.163 ч) | 2.4 / 3.74 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 13 | 120 |
| инцидента нет | 4 | 113 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 250 | 0.765 | 0.098 | 4 | 24.62 |

Ошибки: пропусков 120, роликов с ложными 4 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-13f94d7139 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_0.avi` |
| rwf-c338b48dd8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_1.avi` |
| rwf-7f084273e4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_2.avi` |
| rwf-07fda241d5 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_3.avi` |
| rwf-c4a5401d50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_4.avi` |
| rwf-6c9554a06e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/5QqDgtwEQsI_0.avi` |
| rwf-7b5e5ea11d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_0.avi` |
| rwf-a7acc9c8a8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_2.avi` |
| rwf-7d112211bc | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_3.avi` |
| rwf-556a487a74 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_1.avi` |
| rwf-d6c8cd770b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_2.avi` |
| rwf-2434199bde | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/88ndrvAZpE8_1.avi` |
| rwf-b9a058dc37 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/8mxsp2RTU6M_0.avi` |
| rwf-4d8428cf07 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CBfRtxkO1bE_0.avi` |
| rwf-f384ce3f34 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CBfRtxkO1bE_1.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-8c7688e122 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/7R1m3V8C30g_0.avi` |
| rwf-8e74bd62a5 | cctv | [3.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/cWJ92fkhME4_0.avi` |
| rwf-0463163f8e | cctv | [4.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/oMZpqizQ_0.avi` |
| rwf-64c61382c4 | cctv | [4.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/tmm7AxKl_0.avi` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.008 | 0.015 | 1 | 132 | 0 | 0 | 0.0 (на 0.163 ч) | 4.5 / 4.5 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 1 | 132 |
| инцидента нет | 0 | 117 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 250 | 1.0 | 0.008 | 0 | 0.0 |

Ошибки: пропусков 132, роликов с ложными 0 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-13f94d7139 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_0.avi` |
| rwf-c338b48dd8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_1.avi` |
| rwf-7f084273e4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_2.avi` |
| rwf-07fda241d5 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_3.avi` |
| rwf-c4a5401d50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_4.avi` |
| rwf-6c9554a06e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/5QqDgtwEQsI_0.avi` |
| rwf-7b5e5ea11d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_0.avi` |
| rwf-a7acc9c8a8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_2.avi` |
| rwf-7d112211bc | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_3.avi` |
| rwf-ef5a69375e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_0.avi` |
| rwf-556a487a74 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_1.avi` |
| rwf-d6c8cd770b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_2.avi` |
| rwf-ca261e130e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/88ndrvAZpE8_0.avi` |
| rwf-2434199bde | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/88ndrvAZpE8_1.avi` |
| rwf-b9a058dc37 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/8mxsp2RTU6M_0.avi` |
