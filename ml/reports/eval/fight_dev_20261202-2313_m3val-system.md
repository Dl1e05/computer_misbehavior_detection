# Оценка: fight / dev — 2026-12-02 23:13

Роликов: 250 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight_skeleton_m2_v2.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v1.pt"}, "confirm_thr": 0.9266}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-heur-0.1.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.778 | 0.684 | 0.728 | 91 | 42 | 26 | 33 | 160.0 (на 0.163 ч) | 1.4 / 4.45 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 91 | 42 |
| инцидента нет | 22 | 95 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 250 | 0.778 | 0.684 | 26 | 160.0 |

Ошибки: пропусков 42, роликов с ложными 22 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-13f94d7139 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_0.avi` |
| rwf-7f084273e4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_2.avi` |
| rwf-07fda241d5 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_3.avi` |
| rwf-c4a5401d50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_4.avi` |
| rwf-7b5e5ea11d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_0.avi` |
| rwf-a7acc9c8a8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_2.avi` |
| rwf-7d112211bc | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_3.avi` |
| rwf-ea94645a50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CBfRtxkO1bE_2.avi` |
| rwf-ea96a0a90d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/dOM7frJMFbc_0.avi` |
| rwf-b4f9cdf68b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/dOM7frJMFbc_2.avi` |
| rwf-4bf1f92752 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/dxzvtJ4gPC0_1.avi` |
| rwf-9fd0223b0e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/EtRfZ2KP_2.avi` |
| rwf-0820979663 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/EtRfZ2KP_4.avi` |
| rwf-2642a20d67 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/F7W6PQ3V3y8_10.avi` |
| rwf-49be7a6d42 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/F7W6PQ3V3y8_11.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-2569db44c4 | cctv | [3.133, 4.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/3qsou7p57Nk_0.avi` |
| rwf-f05a4667b1 | cctv | [2.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/5z1f5blMBdk_0.avi` |
| rwf-f32eb110b9 | cctv | [1.4, 3.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/6mrIIcAQ2fI_1.avi` |
| rwf-a89f77a2a2 | cctv | [0.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/88ndrvAZpE8_1.avi` |
| rwf-7cb59ed14e | cctv | [2.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/BKtajPcB_0.avi` |
| rwf-e31e501e36 | cctv | [4.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/BOLcNZ5O_0.avi` |
| rwf-18d3fe57a3 | cctv | [0.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/C3cT1JGv_0.avi` |
| rwf-3649d888c2 | cctv | [3.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/C7Ty4ui5_0.avi` |
| rwf-97a9b02ce3 | cctv | [4.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/cJvLTWGs-SE_0.avi` |
| rwf-72b0d862b3 | cctv | [3.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/CqJB8ZWLZ-o_1.avi` |
| rwf-8e74bd62a5 | cctv | [2.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/cWJ92fkhME4_0.avi` |
| rwf-d0cd22cf7f | cctv | [0.767, 1.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/dOM7frJMFbc_1.avi` |
| rwf-172db0ba1a | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/dOM7frJMFbc_2.avi` |
| rwf-3512eb50dc | cctv | [0.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/dOM7frJMFbc_3.avi` |
| rwf-09dd753b41 | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_NonFight/eUtGwBik_0.avi` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.421 | 0.593 | 56 | 77 | 0 | 13 | 0.0 (на 0.163 ч) | 2.0 / 4.567 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 56 | 77 |
| инцидента нет | 0 | 117 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 250 | 1.0 | 0.421 | 0 | 0.0 |

Ошибки: пропусков 77, роликов с ложными 0 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-13f94d7139 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_0.avi` |
| rwf-7f084273e4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_2.avi` |
| rwf-07fda241d5 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_3.avi` |
| rwf-c4a5401d50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/3kpviz7lAMY_4.avi` |
| rwf-7b5e5ea11d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_0.avi` |
| rwf-a7acc9c8a8 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_2.avi` |
| rwf-7d112211bc | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/6mrIIcAQ2fI_3.avi` |
| rwf-ef5a69375e | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/7R1m3V8C30g_0.avi` |
| rwf-b9a058dc37 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/8mxsp2RTU6M_0.avi` |
| rwf-f384ce3f34 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CBfRtxkO1bE_1.avi` |
| rwf-ea94645a50 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CBfRtxkO1bE_2.avi` |
| rwf-14cceb8add | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CqJB8ZWLZ-o_0.avi` |
| rwf-40605d5df3 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/CqJB8ZWLZ-o_1.avi` |
| rwf-4bb027c8e5 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/cWJ92fkhME4_0.avi` |
| rwf-ca5d45fadf | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/train/Train_Fight/cy1gi3ZJb_c_1.avi` |
