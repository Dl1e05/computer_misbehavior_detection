# Оценка: fight / dev — 2026-12-04 14:20

Роликов: 242 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight/1.0.0/video.pt"}, "confirm_thr": 0.9266, "window_s": 2.0, "end_s": 3.0}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.038 | 0.922 | 0.073 | 47 | 4 | 1198 | 163 | 98.36 (на 12.179 ч) | 1.767 / 10.293 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 36 | 1 |
| инцидента нет | 119 | 86 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.262 | 0.941 | 45 | 314.56 |
| low_conf | 7 | 0.191 | 0.929 | 55 | 325.12 |
| night | 5 | 0.348 | 1.0 | 15 | 275.51 |
| ubi | 242 | 0.038 | 0.922 | 1198 | 98.36 |

Ошибки: пропусков 4, роликов с ложными 147 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_170_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_170_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_215_1_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_215_1_0_0_1.mp4` |
| ubi-f_30_1_0_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_30_1_0_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | [7.0, 11.767, 18.633, 22.9, 35.767, 85.767, 90.267, 99.633, 107.133, 115.133, 116.0] | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_105_1_0_0_0 | ubi;handheld | [0.5] | `data/raw/ubi_fights/fight/F_105_1_0_0_0.mp4` |
| ubi-f_110_1_2_0_0 | ubi;handheld | [0.5, 4.5, 51.633, 53.4, 57.4, 61.633, 71.133, 75.633, 81.0, 92.0, 95.133, 98.633, 105.5, 106.633, 115.767] | `data/raw/ubi_fights/fight/F_110_1_2_0_0.mp4` |
| ubi-f_120_1_0_0_0 | ubi;handheld | [3.0, 55.5, 92.633, 96.4, 97.633] | `data/raw/ubi_fights/fight/F_120_1_0_0_0.mp4` |
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [18.267, 50.0, 51.0, 55.267] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_130_1_2_0_0 | ubi | [6.9, 118.0] | `data/raw/ubi_fights/fight/F_130_1_2_0_0.mp4` |
| ubi-f_135_1_2_0_0 | ubi | [6.5, 34.267] | `data/raw/ubi_fights/fight/F_135_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | [23.633, 59.133, 65.5] | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | [2.267, 11.4, 15.4, 20.133, 26.4, 33.633, 45.133, 46.4, 55.9, 64.133, 68.267, 80.5, 81.0, 83.767, 88.133, 137.633, 140.4, 141.5] | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | [67.5, 73.9, 97.0] | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [26.267, 27.767, 32.0, 35.633, 39.4, 41.267, 46.5, 57.767] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_185_0_0_1_0 | ubi;night | [42.0, 107.4] | `data/raw/ubi_fights/fight/F_185_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | [1.633, 19.633, 44.0, 48.767, 62.9, 65.0, 76.9, 94.9, 100.4, 106.133, 117.267, 128.4] | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_195_1_0_1_0 | ubi;low_conf | [15.9, 33.0, 42.9, 47.4, 52.133, 80.267] | `data/raw/ubi_fights/fight/F_195_1_0_1_0.mp4` |
| ubi-f_200_0_0_0_1 | ubi | [1.767, 8.267, 17.633, 36.633] | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.459 | 0.667 | 0.544 | 34 | 17 | 40 | 83 | 3.28 (на 12.179 ч) | 2.9 / 16.935 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 30 | 7 |
| инцидента нет | 9 | 196 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.857 | 0.706 | 2 | 13.98 |
| low_conf | 7 | 1.0 | 0.429 | 0 | 0.0 |
| night | 5 | 0.857 | 0.75 | 1 | 18.37 |
| ubi | 242 | 0.459 | 0.667 | 40 | 3.28 |

Ошибки: пропусков 15, роликов с ложными 15 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_170_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_170_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_200_0_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
| ubi-f_215_1_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_215_1_0_0_1.mp4` |
| ubi-f_30_1_0_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_30_1_0_0_0.mp4` |
| ubi-f_40_1_0_0_0 | ubi | `data/raw/ubi_fights/fight/F_40_1_0_0_0.mp4` |
| ubi-f_55_1_0_0_0 | ubi;handheld;low_conf | `data/raw/ubi_fights/fight/F_55_1_0_0_0.mp4` |
| ubi-f_65_1_0_0_0 | ubi;handheld;night;low_conf | `data/raw/ubi_fights/fight/F_65_1_0_0_0.mp4` |
| ubi-f_90_1_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_90_1_2_0_0.mp4` |
| ubi-f_93_0_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_93_0_2_0_0.mp4` |
| ubi-f_95_0_0_0_0 | ubi;handheld;low_conf | `data/raw/ubi_fights/fight/F_95_0_0_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [61.267] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_135_1_2_0_0 | ubi | [11.5, 34.267] | `data/raw/ubi_fights/fight/F_135_1_2_0_0.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [33.0, 35.633] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_35_1_2_0_0 | ubi;handheld | [26.267] | `data/raw/ubi_fights/fight/F_35_1_2_0_0.mp4` |
| ubi-f_60_1_2_0_0 | ubi | [28.767] | `data/raw/ubi_fights/fight/F_60_1_2_0_0.mp4` |
| ubi-f_75_0_0_0_0 | ubi | [76.767, 79.767] | `data/raw/ubi_fights/fight/F_75_0_0_0_0.mp4` |
| ubi-n_0_0_0_1_0 | ubi | [17.5, 18.767, 20.5, 20.5, 26.5, 34.267, 40.5] | `data/raw/ubi_fights/normal/N_0_0_0_1_0.mp4` |
| ubi-n_100_1_0_1_0 | ubi | [43.0, 43.4, 54.9, 95.267] | `data/raw/ubi_fights/normal/N_100_1_0_1_0.mp4` |
| ubi-n_151_1_0_1_0 | ubi | [13.0] | `data/raw/ubi_fights/normal/N_151_1_0_1_0.mp4` |
| ubi-n_220_0_0_1_0 | ubi | [14.0] | `data/raw/ubi_fights/normal/N_220_0_0_1_0.mp4` |
| ubi-n_300_0_0_1_0 | ubi | [467.9, 468.5, 469.4, 540.133] | `data/raw/ubi_fights/normal/N_300_0_0_1_0.mp4` |
| ubi-n_525_0_0_1_0 | ubi | [29.0] | `data/raw/ubi_fights/normal/N_525_0_0_1_0.mp4` |
| ubi-n_565_1_0_1_0 | ubi | [335.133, 485.133, 534.133, 621.133, 621.9, 626.267, 722.133] | `data/raw/ubi_fights/normal/N_565_1_0_1_0.mp4` |
| ubi-n_600_1_0_1_0 | ubi | [42.4, 165.633, 166.267] | `data/raw/ubi_fights/normal/N_600_1_0_1_0.mp4` |
| ubi-n_610_1_0_1_0 | ubi | [9.0, 140.5, 261.9] | `data/raw/ubi_fights/normal/N_610_1_0_1_0.mp4` |
