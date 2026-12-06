# Оценка: fight / test — 2026-12-06 04:53

Роликов: 177 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_j.pt"}, "confirm_thr": 0.87359, "window_s": 2.0, "end_s": 3.0, "confirm_hits": 1}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.048 | 0.932 | 0.091 | 69 | 5 | 1381 | 192 | 143.77 (на 9.606 ч) | 3.5 / 22.847 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 37 | 1 |
| инцидента нет | 65 | 74 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 15 | 0.142 | 1.0 | 169 | 424.56 |
| low_conf | 2 | 0.667 | 1.0 | 1 | 54.55 |
| night | 4 | 0.108 | 0.909 | 83 | 404.33 |
| ubi | 177 | 0.048 | 0.932 | 1381 | 143.77 |

Ошибки: пропусков 5, роликов с ложными 96 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_14_0_0_0_0 | ubi;night | `data/raw/ubi_fights/fight/F_14_0_0_0_0.mp4` |
| ubi-f_151_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_151_0_0_1_0.mp4` |
| ubi-f_163_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_163_0_0_1_0.mp4` |
| ubi-f_166_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_166_0_0_1_0.mp4` |
| ubi-f_91_1_1_0_0 | ubi | `data/raw/ubi_fights/fight/F_91_1_1_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_108_0_0_0_0 | ubi;handheld | [0.267] | `data/raw/ubi_fights/fight/F_108_0_0_0_0.mp4` |
| ubi-f_114_0_0_0_0 | ubi | [100.767, 119.0, 133.133, 140.767, 147.133, 157.133, 165.0, 169.133] | `data/raw/ubi_fights/fight/F_114_0_0_0_0.mp4` |
| ubi-f_126_1_0_0_0 | ubi;handheld | [0.267, 4.767, 17.767, 51.767, 54.267, 56.633, 58.9] | `data/raw/ubi_fights/fight/F_126_1_0_0_0.mp4` |
| ubi-f_12_1_0_0_0 | ubi;handheld | [2.9, 10.0, 26.133, 30.767, 37.767, 47.267, 58.133, 72.5, 85.267, 86.767, 95.9, 97.767, 99.0, 112.0, 152.133, 299.0, 307.4, 316.4, 328.9, 339.4, 360.0, 365.767] | `data/raw/ubi_fights/fight/F_12_1_0_0_0.mp4` |
| ubi-f_14_0_0_0_0 | ubi;night | [15.633, 28.133, 65.267, 69.767, 72.767, 73.133, 77.633, 83.4, 85.267, 87.4, 110.9, 118.767, 123.133, 201.133, 225.267, 232.267, 235.5, 236.9, 239.4, 261.0, 264.767, 267.133, 276.0, 277.5, 288.4, 300.5, 301.4, 310.767, 311.5, 333.5, 346.9, 351.133, 352.9, 390.633, 410.4, 412.267, 423.133, 427.5] | `data/raw/ubi_fights/fight/F_14_0_0_0_0.mp4` |
| ubi-f_151_0_0_1_0 | ubi | [21.9, 61.9, 65.133, 91.767] | `data/raw/ubi_fights/fight/F_151_0_0_1_0.mp4` |
| ubi-f_162_1_0_1_0 | ubi | [60.767, 68.133, 129.5, 189.267, 196.4, 209.267, 261.133, 279.133, 299.767, 371.133, 377.767, 450.633, 458.633, 464.9, 480.133, 484.4, 488.5, 489.633, 494.133, 495.4, 546.633, 587.5, 605.9, 618.4, 635.4, 651.133, 656.767, 785.5, 818.5, 828.133, 843.9, 850.133, 862.5] | `data/raw/ubi_fights/fight/F_162_1_0_1_0.mp4` |
| ubi-f_166_0_0_1_0 | ubi | [35.5, 72.767, 88.4, 95.0, 101.4, 102.267, 133.4, 144.9] | `data/raw/ubi_fights/fight/F_166_0_0_1_0.mp4` |
| ubi-f_168_1_0_1_0 | ubi | [23.5, 145.4, 147.0, 184.767, 194.5, 203.5, 220.9, 257.0, 258.4] | `data/raw/ubi_fights/fight/F_168_1_0_1_0.mp4` |
| ubi-f_178_1_0_1_0 | ubi | [55.9] | `data/raw/ubi_fights/fight/F_178_1_0_1_0.mp4` |
| ubi-f_179_0_0_1_1 | ubi;night | [10.0, 12.267, 40.633, 58.9, 65.267, 70.4, 72.767, 79.633, 87.4, 125.9, 138.267, 142.9, 153.267, 170.4] | `data/raw/ubi_fights/fight/F_179_0_0_1_1.mp4` |
| ubi-f_209_1_0_0_0 | ubi | [37.767, 44.767] | `data/raw/ubi_fights/fight/F_209_1_0_0_0.mp4` |
| ubi-f_23_0_0_0_0 | ubi | [43.267, 48.4, 53.633, 58.9, 65.4, 70.267, 77.4, 84.633, 88.4] | `data/raw/ubi_fights/fight/F_23_0_0_0_0.mp4` |
| ubi-f_27_0_2_0_0 | ubi;handheld | [61.133, 64.633, 76.9] | `data/raw/ubi_fights/fight/F_27_0_2_0_0.mp4` |
| ubi-f_2_1_2_0_0 | ubi | [26.133, 30.133, 58.9, 65.133, 68.633] | `data/raw/ubi_fights/fight/F_2_1_2_0_0.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.364 | 0.743 | 0.489 | 55 | 19 | 96 | 123 | 9.99 (на 9.606 ч) | 4.133 / 33.73 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 35 | 3 |
| инцидента нет | 6 | 133 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 15 | 0.444 | 0.857 | 30 | 75.37 |
| low_conf | 2 | 1.0 | 1.0 | 0 | 0.0 |
| night | 4 | 0.185 | 0.455 | 22 | 107.17 |
| ubi | 177 | 0.364 | 0.743 | 96 | 9.99 |

Ошибки: пропусков 10, роликов с ложными 26 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_114_0_0_0_0 | ubi | `data/raw/ubi_fights/fight/F_114_0_0_0_0.mp4` |
| ubi-f_14_0_0_0_0 | ubi;night | `data/raw/ubi_fights/fight/F_14_0_0_0_0.mp4` |
| ubi-f_151_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_151_0_0_1_0.mp4` |
| ubi-f_163_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_163_0_0_1_0.mp4` |
| ubi-f_166_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_166_0_0_1_0.mp4` |
| ubi-f_178_1_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_178_1_0_1_0.mp4` |
| ubi-f_209_1_0_0_0 | ubi | `data/raw/ubi_fights/fight/F_209_1_0_0_0.mp4` |
| ubi-f_3_1_0_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_3_1_0_0_0.mp4` |
| ubi-f_49_1_2_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_49_1_2_0_0.mp4` |
| ubi-f_91_1_1_0_0 | ubi | `data/raw/ubi_fights/fight/F_91_1_1_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_114_0_0_0_0 | ubi | [155.133] | `data/raw/ubi_fights/fight/F_114_0_0_0_0.mp4` |
| ubi-f_126_1_0_0_0 | ubi;handheld | [20.767, 54.267, 56.633, 58.9] | `data/raw/ubi_fights/fight/F_126_1_0_0_0.mp4` |
| ubi-f_12_1_0_0_0 | ubi;handheld | [153.133] | `data/raw/ubi_fights/fight/F_12_1_0_0_0.mp4` |
| ubi-f_14_0_0_0_0 | ubi;night | [65.267, 73.133, 77.633, 85.267, 87.4, 234.267, 239.4, 278.5, 302.4, 310.767] | `data/raw/ubi_fights/fight/F_14_0_0_0_0.mp4` |
| ubi-f_162_1_0_1_0 | ubi | [488.5, 495.4, 605.9, 618.4, 656.767] | `data/raw/ubi_fights/fight/F_162_1_0_1_0.mp4` |
| ubi-f_166_0_0_1_0 | ubi | [35.5, 72.767, 89.4, 95.0, 133.4, 145.9] | `data/raw/ubi_fights/fight/F_166_0_0_1_0.mp4` |
| ubi-f_168_1_0_1_0 | ubi | [148.0, 187.767] | `data/raw/ubi_fights/fight/F_168_1_0_1_0.mp4` |
| ubi-f_179_0_0_1_1 | ubi;night | [58.9] | `data/raw/ubi_fights/fight/F_179_0_0_1_1.mp4` |
| ubi-f_209_1_0_0_0 | ubi | [37.767, 44.767] | `data/raw/ubi_fights/fight/F_209_1_0_0_0.mp4` |
| ubi-f_23_0_0_0_0 | ubi | [43.267, 48.4, 53.633, 58.9, 65.4, 70.267, 77.4] | `data/raw/ubi_fights/fight/F_23_0_0_0_0.mp4` |
| ubi-f_2_1_2_0_0 | ubi | [26.133, 58.9] | `data/raw/ubi_fights/fight/F_2_1_2_0_0.mp4` |
| ubi-f_3_1_0_0_0 | ubi;handheld | [7.5] | `data/raw/ubi_fights/fight/F_3_1_0_0_0.mp4` |
| ubi-f_41_0_0_0_0 | ubi | [89.767, 204.4] | `data/raw/ubi_fights/fight/F_41_0_0_0_0.mp4` |
| ubi-f_49_1_2_0_0 | ubi;handheld | [74.267, 80.4, 84.267] | `data/raw/ubi_fights/fight/F_49_1_2_0_0.mp4` |
| ubi-f_61_0_2_0_0 | ubi;handheld;night | [5.9, 13.9, 13.9, 23.4, 27.4, 53.267, 55.633, 118.4, 172.133] | `data/raw/ubi_fights/fight/F_61_0_2_0_0.mp4` |
