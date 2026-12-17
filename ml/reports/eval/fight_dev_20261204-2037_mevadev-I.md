# Оценка: fight / dev — 2026-12-04 20:37

Роликов: 32 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v8_lin.pt"}, "confirm_thr": 0.7555, "window_s": 2.0, "end_s": 3.0, "scan_every_s": 1, "scan_groups": 2, "scan_full": true}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 72 | 0 | 27.0 (на 2.667 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 15 | 17 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 32 | 0.0 | None | 72 | 27.0 |
| indoor | 24 | 0.0 | None | 72 | 35.99 |
| meva | 32 | 0.0 | None | 72 | 27.0 |
| outdoor | 8 | None | None | 0 | 0.0 |

Ошибки: пропусков 0, роликов с ложными 15 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| mevafight-2018-03-05.13-10-01.school.g419 | cctv;meva;indoor | [34.75] | `data/raw/meva/dev/2018-03-05.13-10-01.school.G419.mp4` |
| mevafight-2018-03-07.10-30-01.school.g419 | cctv;meva;indoor | [70.875, 113.5, 128.0, 168.5, 239.0, 240.0] | `data/raw/meva/dev/2018-03-07.10-30-01.school.G419.mp4` |
| mevafight-2018-03-12.10-00-01.school.g419 | cctv;meva;indoor | [267.5] | `data/raw/meva/dev/2018-03-12.10-00-01.school.G419.mp4` |
| mevafight-2018-03-13.16-25-01.school.g419 | cctv;meva;indoor | [0.5, 105.0] | `data/raw/meva/dev/2018-03-13.16-25-01.school.G419.mp4` |
| mevafight-2018-03-15.15-55-01.school.g419 | cctv;meva;indoor | [198.375, 200.875, 208.75] | `data/raw/meva/dev/2018-03-15.15-55-01.school.G419.mp4` |
| mevafight-2018-03-05.09-55-02.school.g420 | cctv;meva;indoor | [41.0, 46.375, 59.625] | `data/raw/meva/dev/2018-03-05.09-55-02.school.G420.mp4` |
| mevafight-2018-03-07.10-25-00.school.g420 | cctv;meva;indoor | [98.75, 114.625, 172.875, 205.875, 241.125, 253.625, 256.125, 297.0] | `data/raw/meva/dev/2018-03-07.10-25-00.school.G420.mp4` |
| mevafight-2018-03-11.11-45-00.school.g420 | cctv;meva;indoor | [134.375, 175.875, 237.625, 244.625, 247.0, 263.125, 267.125, 277.5] | `data/raw/meva/dev/2018-03-11.11-45-00.school.G420.mp4` |
| mevafight-2018-03-12.10-00-00.school.g420 | cctv;meva;indoor | [186.75, 187.875, 264.625, 276.75, 280.25] | `data/raw/meva/dev/2018-03-12.10-00-00.school.G420.mp4` |
| mevafight-2018-03-13.16-25-01.school.g420 | cctv;meva;indoor | [0.875, 6.25, 20.25, 243.75] | `data/raw/meva/dev/2018-03-13.16-25-01.school.G420.mp4` |
| mevafight-2018-03-15.15-55-00.school.g420 | cctv;meva;indoor | [75.75, 197.5, 208.625, 213.625] | `data/raw/meva/dev/2018-03-15.15-55-00.school.G420.mp4` |
| mevafight-2018-03-05.10-05-01.bus.g331 | cctv;meva;indoor | [140.75] | `data/raw/meva/dev/2018-03-05.10-05-01.bus.G331.mp4` |
| mevafight-2018-03-07.10-50-00.bus.g331 | cctv;meva;indoor | [55.875, 67.25, 91.125, 174.875, 221.25, 267.375, 273.0] | `data/raw/meva/dev/2018-03-07.10-50-00.bus.G331.mp4` |
| mevafight-2018-03-07.17-20-00.bus.g331 | cctv;meva;indoor | [0.25, 6.75, 16.5, 26.875, 32.625, 38.375, 46.125, 87.125, 148.375, 154.625, 162.75, 165.5, 182.125, 207.0, 283.75] | `data/raw/meva/dev/2018-03-07.17-20-00.bus.G331.mp4` |
| mevafight-2018-03-15.15-55-00.bus.g331 | cctv;meva;indoor | [37.625, 91.0, 108.0, 270.125] | `data/raw/meva/dev/2018-03-15.15-55-00.bus.G331.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.0 | None | 0.0 | 0 | 0 | 2 | 0 | 0.75 (на 2.667 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 0 |
| инцидента нет | 2 | 30 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 32 | 0.0 | None | 2 | 0.75 |
| indoor | 24 | 0.0 | None | 2 | 1.0 |
| meva | 32 | 0.0 | None | 2 | 0.75 |
| outdoor | 8 | None | None | 0 | 0.0 |

Ошибки: пропусков 0, роликов с ложными 2 (полный список — в .json).

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| mevafight-2018-03-12.10-00-01.school.g419 | cctv;meva;indoor | [267.5] | `data/raw/meva/dev/2018-03-12.10-00-01.school.G419.mp4` |
| mevafight-2018-03-05.09-55-02.school.g420 | cctv;meva;indoor | [47.375] | `data/raw/meva/dev/2018-03-05.09-55-02.school.G420.mp4` |
