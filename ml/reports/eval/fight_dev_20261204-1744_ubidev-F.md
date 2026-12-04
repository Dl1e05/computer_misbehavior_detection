# Оценка: fight / dev — 2026-12-04 17:44

Роликов: 242 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v5m_mlp.pt"}, "confirm_thr": 0.9213, "window_s": 2.0, "end_s": 3.0, "scan_every_s": 1, "scan_groups": 2, "scan_full": true}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.037 | 0.941 | 0.072 | 48 | 3 | 1239 | 212 | 101.73 (на 12.179 ч) | 1.0 / 9.95 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 37 | 0 |
| инцидента нет | 121 | 84 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.258 | 1.0 | 49 | 342.52 |
| low_conf | 7 | 0.186 | 0.929 | 57 | 336.95 |
| night | 5 | 0.32 | 1.0 | 17 | 312.24 |
| ubi | 242 | 0.037 | 0.941 | 1239 | 101.73 |

Ошибки: пропусков 3, роликов с ложными 150 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_170_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_170_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_200_0_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | [7.0, 11.767, 18.633, 22.9, 35.767, 85.767, 90.267, 99.633, 107.133, 115.133, 116.0] | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_105_1_0_0_0 | ubi;handheld | [0.5] | `data/raw/ubi_fights/fight/F_105_1_0_0_0.mp4` |
| ubi-f_110_1_2_0_0 | ubi;handheld | [0.5, 10.0, 11.0, 18.0, 51.633, 53.4, 54.767, 57.4, 61.633, 66.767, 71.133, 81.0, 85.767, 92.0, 95.133, 98.633, 105.5, 106.633, 115.767, 123.133] | `data/raw/ubi_fights/fight/F_110_1_2_0_0.mp4` |
| ubi-f_120_1_0_0_0 | ubi;handheld | [3.0, 55.5, 96.4, 97.633] | `data/raw/ubi_fights/fight/F_120_1_0_0_0.mp4` |
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [18.267, 50.0, 51.0, 55.267] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_130_1_2_0_0 | ubi | [6.9, 15.0, 97.133, 118.0, 122.133] | `data/raw/ubi_fights/fight/F_130_1_2_0_0.mp4` |
| ubi-f_135_1_2_0_0 | ubi | [6.5, 34.267] | `data/raw/ubi_fights/fight/F_135_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | [23.633, 59.133, 65.5] | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | [2.267, 7.767, 11.4, 15.4, 20.133, 33.633, 45.133, 46.4, 55.9, 64.133, 68.267, 80.5, 81.0, 83.767, 88.133, 140.4, 141.5] | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | [67.5, 73.9, 82.9, 97.0] | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [27.767, 31.767, 35.633, 54.767] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_185_0_0_1_0 | ubi;night | [29.4, 42.0, 42.267] | `data/raw/ubi_fights/fight/F_185_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | [1.633, 19.633, 44.0, 48.767, 62.9, 65.0, 76.9, 92.133, 94.9, 100.4, 106.133, 117.267, 128.4] | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_195_1_0_1_0 | ubi;low_conf | [15.9, 33.0, 38.0, 42.9, 47.4, 51.0, 80.267] | `data/raw/ubi_fights/fight/F_195_1_0_1_0.mp4` |
| ubi-f_200_0_0_0_1 | ubi | [1.767, 8.267, 17.633, 36.633] | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.292 | 0.824 | 0.431 | 42 | 9 | 102 | 166 | 8.37 (на 12.179 ч) | 2.0 / 10.995 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 35 | 2 |
| инцидента нет | 20 | 185 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| handheld | 11 | 0.5 | 0.824 | 14 | 97.86 |
| low_conf | 7 | 0.474 | 0.643 | 10 | 59.11 |
| night | 5 | 0.583 | 0.875 | 5 | 91.84 |
| ubi | 242 | 0.292 | 0.824 | 102 | 8.37 |

Ошибки: пропусков 7, роликов с ложными 37 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| ubi-f_101_1_2_0_0 | ubi | `data/raw/ubi_fights/fight/F_101_1_2_0_0.mp4` |
| ubi-f_170_0_0_1_0 | ubi | `data/raw/ubi_fights/fight/F_170_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_200_0_0_0_1 | ubi | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
| ubi-f_55_1_0_0_0 | ubi;handheld;low_conf | `data/raw/ubi_fights/fight/F_55_1_0_0_0.mp4` |
| ubi-f_65_1_0_0_0 | ubi;handheld;night;low_conf | `data/raw/ubi_fights/fight/F_65_1_0_0_0.mp4` |
| ubi-f_95_0_0_0_0 | ubi;handheld;low_conf | `data/raw/ubi_fights/fight/F_95_0_0_0_0.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| ubi-f_110_1_2_0_0 | ubi;handheld | [3.0, 10.0, 11.0, 18.0, 51.633, 54.767, 66.767, 73.767, 85.767, 106.633, 123.133] | `data/raw/ubi_fights/fight/F_110_1_2_0_0.mp4` |
| ubi-f_125_0_2_0_0 | ubi;handheld;night | [59.267] | `data/raw/ubi_fights/fight/F_125_0_2_0_0.mp4` |
| ubi-f_130_1_2_0_0 | ubi | [15.0, 97.133, 122.133] | `data/raw/ubi_fights/fight/F_130_1_2_0_0.mp4` |
| ubi-f_140_0_0_0_0 | ubi | [67.5] | `data/raw/ubi_fights/fight/F_140_0_0_0_0.mp4` |
| ubi-f_150_0_1_0_0 | ubi;low_conf | [7.767, 23.133, 77.267, 140.4, 141.5] | `data/raw/ubi_fights/fight/F_150_0_1_0_0.mp4` |
| ubi-f_158_1_0_1_1 | ubi;night;low_conf | [82.9] | `data/raw/ubi_fights/fight/F_158_1_0_1_1.mp4` |
| ubi-f_175_0_1_0_0 | ubi | [27.767, 31.767, 35.633, 54.767] | `data/raw/ubi_fights/fight/F_175_0_1_0_0.mp4` |
| ubi-f_185_0_0_1_0 | ubi;night | [29.4, 42.0, 42.267] | `data/raw/ubi_fights/fight/F_185_0_0_1_0.mp4` |
| ubi-f_190_0_0_1_1 | ubi;low_conf | [92.133] | `data/raw/ubi_fights/fight/F_190_0_0_1_1.mp4` |
| ubi-f_195_1_0_1_0 | ubi;low_conf | [38.0, 51.0] | `data/raw/ubi_fights/fight/F_195_1_0_1_0.mp4` |
| ubi-f_200_0_0_0_1 | ubi | [10.0, 37.633] | `data/raw/ubi_fights/fight/F_200_0_0_0_1.mp4` |
| ubi-f_205_0_1_0_0 | ubi | [11.767] | `data/raw/ubi_fights/fight/F_205_0_1_0_0.mp4` |
| ubi-f_30_1_0_0_0 | ubi;handheld | [48.0] | `data/raw/ubi_fights/fight/F_30_1_0_0_0.mp4` |
| ubi-f_70_1_2_0_0 | ubi | [8.267, 23.133, 26.133] | `data/raw/ubi_fights/fight/F_70_1_2_0_0.mp4` |
| ubi-f_75_0_0_0_0 | ubi | [55.4] | `data/raw/ubi_fights/fight/F_75_0_0_0_0.mp4` |
