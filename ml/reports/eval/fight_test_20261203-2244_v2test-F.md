# Оценка: fight / test — 2026-12-03 22:44

Роликов: 225 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight/1.0.0/skeleton.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v5m_mlp.pt"}, "confirm_thr": 0.9213, "window_s": 2.0, "end_s": 3.0, "scan_every_s": 1, "scan_groups": 2, "scan_full": true}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-m2m3-1.0.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.529 | 0.692 | 0.599 | 74 | 33 | 66 | 22 | 32.13 (на 2.054 ч) | 0.822 / 1.728 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 74 | 33 |
| инцидента нет | 33 | 85 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 225 | 0.529 | 0.692 | 66 | 32.13 |
| indoor | 16 | 0.0 | None | 41 | 30.75 |
| meva | 24 | 0.0 | None | 42 | 21.0 |
| outdoor | 8 | 0.0 | None | 1 | 1.5 |
| scf | 201 | 0.755 | 0.692 | 24 | 442.11 |

Ошибки: пропусков 33, роликов с ложными 33 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| scf-fi017 | cctv;scf | `data/raw/scf/repo/fight/fi017.mp4` |
| scf-fi018 | cctv;scf | `data/raw/scf/repo/fight/fi018.mp4` |
| scf-fi022 | cctv;scf | `data/raw/scf/repo/fight/fi022.mp4` |
| scf-fi025 | cctv;scf | `data/raw/scf/repo/fight/fi025.mp4` |
| scf-fi044 | cctv;scf | `data/raw/scf/repo/fight/fi044.mp4` |
| scf-fi046 | cctv;scf | `data/raw/scf/repo/fight/fi046.mp4` |
| scf-fi049 | cctv;scf | `data/raw/scf/repo/fight/fi049.mp4` |
| scf-fi052 | cctv;scf | `data/raw/scf/repo/fight/fi052.mp4` |
| scf-fi053 | cctv;scf | `data/raw/scf/repo/fight/fi053.mp4` |
| scf-fi055 | cctv;scf | `data/raw/scf/repo/fight/fi055.mp4` |
| scf-fi056 | cctv;scf | `data/raw/scf/repo/fight/fi056.mp4` |
| scf-fi057 | cctv;scf | `data/raw/scf/repo/fight/fi057.mp4` |
| scf-fi058 | cctv;scf | `data/raw/scf/repo/fight/fi058.mp4` |
| scf-fi071 | cctv;scf | `data/raw/scf/repo/fight/fi071.mp4` |
| scf-fi075 | cctv;scf | `data/raw/scf/repo/fight/fi075.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| mevafight-2018-03-05.09-55-01.school.g421 | cctv;meva;indoor | [68.25, 70.25, 76.25, 108.625, 147.0, 175.625, 176.875, 179.0] | `data/raw/meva/test/2018-03-05.09-55-01.school.G421.mp4` |
| mevafight-2018-03-07.11-30-01.school.g421 | cctv;meva;indoor | [166.75, 187.75] | `data/raw/meva/test/2018-03-07.11-30-01.school.G421.mp4` |
| mevafight-2018-03-09.10-15-00.school.g421 | cctv;meva;indoor | [19.0, 28.0, 34.5, 38.625, 98.75, 143.5] | `data/raw/meva/test/2018-03-09.10-15-00.school.G421.mp4` |
| mevafight-2018-03-11.13-55-01.school.g421 | cctv;meva;indoor | [83.0, 134.375, 168.875, 181.875, 190.375, 200.75, 208.625, 216.0, 248.75, 255.625, 259.625] | `data/raw/meva/test/2018-03-11.13-55-01.school.G421.mp4` |
| mevafight-2018-03-12.10-00-01.school.g421 | cctv;meva;indoor | [239.5, 245.0] | `data/raw/meva/test/2018-03-12.10-00-01.school.G421.mp4` |
| mevafight-2018-03-13.16-10-00.school.g421 | cctv;meva;indoor | [111.375, 174.0] | `data/raw/meva/test/2018-03-13.16-10-00.school.G421.mp4` |
| mevafight-2018-03-15.15-55-00.school.g421 | cctv;meva;indoor | [40.25, 60.0, 67.375, 135.5, 292.875] | `data/raw/meva/test/2018-03-15.15-55-00.school.G421.mp4` |
| mevafight-2018-03-11.11-55-00.school.g423 | cctv;meva;indoor | [110.0] | `data/raw/meva/test/2018-03-11.11-55-00.school.G423.mp4` |
| mevafight-2018-03-12.10-00-01.school.g423 | cctv;meva;indoor | [6.875, 100.75, 216.125, 264.625] | `data/raw/meva/test/2018-03-12.10-00-01.school.G423.mp4` |
| mevafight-2018-03-15.15-55-06.hospital.g341 | cctv;meva;outdoor | [47.5] | `data/raw/meva/test/2018-03-15.15-55-06.hospital.G341.mp4` |
| scf-nofi009 | cctv;scf | [0.267] | `data/raw/scf/repo/noFight/nofi009.mp4` |
| scf-nofi012 | cctv;scf | [0.4] | `data/raw/scf/repo/noFight/nofi012.mp4` |
| scf-nofi019 | cctv;scf | [0.5] | `data/raw/scf/repo/noFight/nofi019.mp4` |
| scf-nofi021 | cctv;scf | [1.001, 2.002] | `data/raw/scf/repo/noFight/nofi021.mp4` |
| scf-nofi022 | cctv;scf | [1.001] | `data/raw/scf/repo/noFight/nofi022.mp4` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.922 | 0.551 | 0.69 | 59 | 48 | 5 | 6 | 2.43 (на 2.054 ч) | 1.001 / 2.0 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 59 | 48 |
| инцидента нет | 4 | 114 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 225 | 0.922 | 0.551 | 5 | 2.43 |
| indoor | 16 | None | None | 0 | 0.0 |
| meva | 24 | None | None | 0 | 0.0 |
| outdoor | 8 | None | None | 0 | 0.0 |
| scf | 201 | 0.922 | 0.551 | 5 | 92.11 |

Ошибки: пропусков 48, роликов с ложными 4 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| scf-fi017 | cctv;scf | `data/raw/scf/repo/fight/fi017.mp4` |
| scf-fi018 | cctv;scf | `data/raw/scf/repo/fight/fi018.mp4` |
| scf-fi020 | cctv;scf | `data/raw/scf/repo/fight/fi020.mp4` |
| scf-fi022 | cctv;scf | `data/raw/scf/repo/fight/fi022.mp4` |
| scf-fi025 | cctv;scf | `data/raw/scf/repo/fight/fi025.mp4` |
| scf-fi044 | cctv;scf | `data/raw/scf/repo/fight/fi044.mp4` |
| scf-fi046 | cctv;scf | `data/raw/scf/repo/fight/fi046.mp4` |
| scf-fi049 | cctv;scf | `data/raw/scf/repo/fight/fi049.mp4` |
| scf-fi052 | cctv;scf | `data/raw/scf/repo/fight/fi052.mp4` |
| scf-fi053 | cctv;scf | `data/raw/scf/repo/fight/fi053.mp4` |
| scf-fi055 | cctv;scf | `data/raw/scf/repo/fight/fi055.mp4` |
| scf-fi056 | cctv;scf | `data/raw/scf/repo/fight/fi056.mp4` |
| scf-fi057 | cctv;scf | `data/raw/scf/repo/fight/fi057.mp4` |
| scf-fi058 | cctv;scf | `data/raw/scf/repo/fight/fi058.mp4` |
| scf-fi071 | cctv;scf | `data/raw/scf/repo/fight/fi071.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| scf-nofi021 | cctv;scf | [1.001, 2.002] | `data/raw/scf/repo/noFight/nofi021.mp4` |
| scf-nofi048 | cctv;scf | [1.52] | `data/raw/scf/repo/noFight/nofi048.mp4` |
| scf-nofi111 | cctv;scf | [1.902] | `data/raw/scf/repo/noFight/nofi111.mp4` |
| scf-nofi122 | cctv;scf | [1.768] | `data/raw/scf/repo/noFight/nofi122.mp4` |
