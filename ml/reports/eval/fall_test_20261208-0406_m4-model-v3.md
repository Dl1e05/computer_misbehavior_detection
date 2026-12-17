# Оценка: fall / test — 2026-12-08 04:06

Роликов: 207 (все); process_fps 8.0; удержание последнего кадра 5.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fall_model": {"weights": "weights/fall/m4_v3.pt", "fall_thr": 0.9, "ground_thr": 0.3, "still_s": 2.0, "still_motion": 0.05}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0`

## fall_model / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.947 | 0.45 | 0.61 | 36 | 44 | 2 | 0 | 0.43 (на 4.672 ч) | 5.545 / 10.915 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 36 | 44 |
| инцидента нет | 2 | 125 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| adl | 79 | 0.0 | None | 2 | 4.08 |
| adl_sit | 22 | 0.0 | None | 1 | 5.71 |
| caucafall | 100 | 0.96 | 0.48 | 1 | 4.22 |
| cctv | 48 | None | None | 0 | 0.0 |
| corner_high | 159 | 0.947 | 0.45 | 2 | 3.3 |
| indoor | 48 | None | None | 0 | 0.0 |
| le2i | 59 | 0.923 | 0.4 | 1 | 2.71 |
| lecture_room | 27 | 1.0 | 0.286 | 0 | 0.0 |
| meva | 48 | None | None | 0 | 0.0 |
| night | 20 | 0.75 | 0.3 | 1 | 20.57 |
| office | 32 | 0.889 | 0.5 | 1 | 5.56 |

Ошибки: пропусков 44, роликов с ложными 2 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| cauca-FallRightS1 | caucafall;corner_high | `data/raw/caucafall/fall/FallRightS1.avi` |
| cauca-FallSittingS1 | caucafall;corner_high | `data/raw/caucafall/fall/FallSittingS1.avi` |
| cauca-FallRightS2 | caucafall;corner_high | `data/raw/caucafall/fall/FallRightS2.avi` |
| cauca-FallSittingS2 | caucafall;corner_high | `data/raw/caucafall/fall/FallSittingS2.avi` |
| cauca-FallBackwardsS3 | caucafall;corner_high | `data/raw/caucafall/fall/FallBackwardsS3.avi` |
| cauca-FallForwardS3 | caucafall;corner_high | `data/raw/caucafall/fall/FallForwardS3.avi` |
| cauca-FallLeftS3 | caucafall;corner_high | `data/raw/caucafall/fall/FallLeftS3.avi` |
| cauca-FallSittingS3 | caucafall;corner_high | `data/raw/caucafall/fall/FallSittingS3.avi` |
| cauca-FallSittingS4 | caucafall;corner_high | `data/raw/caucafall/fall/FallSittingS4.avi` |
| cauca-FallLeftS5 | caucafall;corner_high | `data/raw/caucafall/fall/FallLeftS5.avi` |
| cauca-FallBackwardsS6 | caucafall;corner_high;night | `data/raw/caucafall/fall/FallBackwardsS6.avi` |
| cauca-FallForwardS6 | caucafall;corner_high;night | `data/raw/caucafall/fall/FallForwardS6.avi` |
| cauca-FallLeftS6 | caucafall;corner_high;night | `data/raw/caucafall/fall/FallLeftS6.avi` |
| cauca-FallRightS6 | caucafall;corner_high;night | `data/raw/caucafall/fall/FallRightS6.avi` |
| cauca-FallSittingS6 | caucafall;corner_high;night | `data/raw/caucafall/fall/FallSittingS6.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| cauca-PickupobjectS6 | caucafall;corner_high;night;adl | [7.4] | `data/raw/caucafall/adl/PickupobjectS6.avi` |
| le2i-office-25 | le2i;corner_high;office;adl;adl_sit | [18.64] | `data/raw/le2i/Office/video_25.avi` |
