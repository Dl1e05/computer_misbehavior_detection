# Оценка: fight / dev — 2026-12-04 20:20

Роликов: 242 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v8_lin.pt"}, "confirm_thr": 0.7555, "window_s": 2.0, "end_s": 3.0, "scan_every_s": 1, "scan_groups": 2, "scan_full": true}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.034 | 0.941 | 0.065 | 48 | 3 | 1369 | 216 | 112.4 (на 12.179 ч) | 1.0 / 16.343 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 37 | 0 |
| инцидента нет | 130 | 75 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.213 | 0.941 | 59 | 412.43 |
| low_conf | 7 | 0.171 | 0.929 | 63 | 372.41 |
| night | 5 | 0.286 | 1.0 | 20 | 367.35 |
| ubi | 242 | 0.034 | 0.941 | 1369 | 112.4 |

Ошибки: пропусков 3, роликов с ложными 160 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_200_0_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
| ubi-f_30_1_0_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_30_1_0_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | [3.0, 7.0, 11.767, 18.633, 22.9, 35.767, 85.767, 90.267, 99.633, 107.133, 115.133, 116.0] | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_105_1_0_0_0 | ubi;handheld | [0.5, 6.0] | `data/raw/ubi_fights/fight/F_105_1_0_0_0.mp4` |
| ubi-f_110_1_2_0_0 | ubi;handheld | [0.5, 9.0, 10.0, 11.0, 16.0, 50.767, 50.767, 51.633, 53.4, 53.767, 55.767, 56.767, 56.767, 66.767, 90.767, 90.767, 91.767, 94.767, 97.767, 106.633, 115.767] | `data/raw/ubi_fights/fight/F_110_1_2_0_0.mp4` |
| ubi-f_120_1_0_0_0 | ubi;handheld | [3.0, 55.5, 96.4, 97.4, 109.4] | `data/raw/ubi_fights/fight/F_120_1_0_0_0.mp4` |
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [18.267, 47.5, 50.0, 51.0, 54.9] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_130_1_2_0_0 | ubi | [6.9, 14.0, 95.133, 118.0, 123.133] | `data/raw/ubi_fights/fight/F_130_1_2_0_0.mp4` |
| ubi-f_135_1_2_0_0 | ubi | [6.5, 18.5, 22.5, 34.267] | `data/raw/ubi_fights/fight/F_135_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | [23.133, 59.133, 65.5] | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | [2.267, 7.767, 15.4, 20.133, 33.633, 45.133, 46.4, 55.9, 62.0, 68.267, 80.5, 81.0, 83.767, 88.133, 140.4, 141.5] | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | [35.5, 38.5, 67.5, 73.9, 96.4] | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [27.767, 31.767, 35.633, 54.767] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_185_0_0_1_0 | ubi;night | [29.4, 42.0, 42.267] | `data/raw/ubi_fights/fight/F_185_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | [1.633, 19.633, 28.5, 44.0, 48.767, 62.9, 65.0, 76.9, 92.133, 93.133, 94.133, 100.4, 106.133, 111.133, 117.267, 128.4] | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_195_1_0_1_0 | ubi;low_conf | [15.9, 33.0, 42.9, 47.4, 51.0, 80.267, 81.0] | `data/raw/ubi_fights/fight/F_195_1_0_1_0.mp4` |
| ubi-f_200_0_0_0_1 | ubi | [1.767, 8.267, 17.633, 28.0, 78.0] | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.121 | 0.863 | 0.212 | 44 | 7 | 321 | 193 | 26.36 (на 12.179 ч) | 1.333 / 17.44 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 37 | 0 |
| инцидента нет | 43 | 162 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.262 | 0.941 | 45 | 314.56 |
| low_conf | 7 | 0.273 | 0.857 | 32 | 189.16 |
| night | 5 | 0.364 | 1.0 | 14 | 257.14 |
| ubi | 242 | 0.121 | 0.863 | 321 | 26.36 |

Ошибки: пропусков 6, роликов с ложными 72 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_170_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_170_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_200_0_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
| ubi-f_30_1_0_0_0 | ubi;handheld | `data/raw/ubi_fights/fight/F_30_1_0_0_0.mp4` |
| ubi-f_93_0_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_93_0_2_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | [3.0] | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_105_1_0_0_0 | ubi;handheld | [6.0] | `data/raw/ubi_fights/fight/F_105_1_0_0_0.mp4` |
| ubi-f_110_1_2_0_0 | ubi;handheld | [2.0, 9.0, 10.0, 11.0, 16.0, 50.767, 50.767, 51.633, 53.767, 55.767, 56.767, 56.767, 66.767, 90.767, 90.767, 91.767, 94.767, 97.767, 106.633, 116.767] | `data/raw/ubi_fights/fight/F_110_1_2_0_0.mp4` |
| ubi-f_120_1_0_0_0 | ubi;handheld | [97.4, 109.4] | `data/raw/ubi_fights/fight/F_120_1_0_0_0.mp4` |
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [47.5, 54.9] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_130_1_2_0_0 | ubi | [14.0, 95.133, 123.133] | `data/raw/ubi_fights/fight/F_130_1_2_0_0.mp4` |
| ubi-f_135_1_2_0_0 | ubi | [14.5, 18.5, 22.5] | `data/raw/ubi_fights/fight/F_135_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | [23.133, 67.5] | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | [7.767, 22.767, 34.633, 62.0, 77.267, 140.4] | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | [35.5, 38.5, 74.9, 96.4] | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [27.767, 31.767, 35.633, 54.767] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_185_0_0_1_0 | ubi;night | [29.4, 42.0, 42.267] | `data/raw/ubi_fights/fight/F_185_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | [28.5, 77.9, 92.133, 93.133, 94.133, 111.133] | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_195_1_0_1_0 | ubi;low_conf | [51.0, 81.0] | `data/raw/ubi_fights/fight/F_195_1_0_1_0.mp4` |
| ubi-f_200_0_0_0_1 | ubi | [9.0, 28.0, 78.0] | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
