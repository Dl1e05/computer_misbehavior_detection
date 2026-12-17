# Оценка: fire / test — 2026-11-29 15:21

Роликов: 49 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}, "smoke": {}}`
Модели: `ml-0.1.0/fire-yolo26n-0.2.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-0.2.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.5 | 4 | 4 | 4 | 0 | 10.33 (на 0.387 ч) | 1.602 / 3.443 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 4 | 1 |
| инцидента нет | 4 | 40 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 38 | 0.0 | None | 3 | 10.27 |
| flame | 5 | 1.0 | 0.5 | 0 | 0.0 |
| handheld | 3 | 1.0 | 0.5 | 0 | 0.0 |
| hard_negative | 22 | 0.0 | None | 4 | 20.46 |

Ошибки: пропусков 3, роликов с ложными 4 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| furg-hand_held_nasa_training | flame;handheld | `data/raw/furg/repo/hand_held_nasa_training.mp4` |
| furg-hand_held_nasa_training2 | flame;handheld | `data/raw/furg/repo/hand_held_nasa_training2.mp4` |
| kmu-flame4 | flame | `data/raw/kmu/flame/flame4.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp29 | cctv;hard_negative | [15.5] | `data/raw/d-fire/Videos/FP29.mp4` |
| dfire-fp31 | cctv;hard_negative | [4.2] | `data/raw/d-fire/Videos/FP31.mp4` |
| dfire-fp40 | cctv;hard_negative | [4.513] | `data/raw/d-fire/Videos/FP40.mp4` |
| furg-cleaner | hard_negative | [115.516] | `data/raw/furg/repo/cleaner.mp4` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.677 | 0.955 | 0.792 | 21 | 1 | 10 | 0 | 41.81 (на 0.239 ч) | 1.5 / 8.0 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 21 | 1 |
| инцидента нет | 10 | 17 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 38 | 0.84 | 0.955 | 4 | 36.76 |
| flame | 5 | 0.0 | None | 4 | 91.5 |
| handheld | 3 | 0.0 | None | 3 | 86.34 |
| hard_negative | 22 | 0.0 | None | 6 | 30.69 |

Ошибки: пропусков 1, роликов с ложными 10 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| dfire-vp5 | cctv | `data/raw/d-fire/Videos/VP5.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp19 | cctv;hard_negative | [1.5] | `data/raw/d-fire/Videos/FP19.mp4` |
| dfire-fp22 | cctv;hard_negative | [2.0] | `data/raw/d-fire/Videos/FP22.mp4` |
| dfire-fp40 | cctv;hard_negative | [1.159] | `data/raw/d-fire/Videos/FP40.mp4` |
| dfire-fp8 | cctv;hard_negative | [1.5] | `data/raw/d-fire/Videos/FP8.mp4` |
| furg-cleaner | hard_negative | [85.152] | `data/raw/furg/repo/cleaner.mp4` |
| furg-hand_held_camera_wildfire | flame;handheld | [3.003] | `data/raw/furg/repo/hand_held_camera_wildfire.mp4` |
| furg-hand_held_nasa_training | flame;handheld | [12.012] | `data/raw/furg/repo/hand_held_nasa_training.mp4` |
| furg-hand_held_nasa_training2 | flame;handheld | [9.776] | `data/raw/furg/repo/hand_held_nasa_training2.mp4` |
| kmu-flame1 | flame | [1.125] | `data/raw/kmu/flame/flame1.avi` |
| kmu-smoke_or_flame_like_object_10 | hard_negative | [1.5] | `data/raw/kmu/flame_like/smoke_or_flame_like_object_10.avi` |
