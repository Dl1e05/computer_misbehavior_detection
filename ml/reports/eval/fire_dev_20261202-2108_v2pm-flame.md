# Оценка: fire / dev — 2026-12-02 21:08

Роликов: 89 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05, "person_mask": true}, "smoke": {"person_mask": true}}`
Модели: `ml-0.1.0/fire-yolo26n-1.0.0/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-1.0.0/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.842 | 0.889 | 0.865 | 16 | 2 | 3 | 0 | 3.78 (на 0.793 ч) | 1.134 / 18.11 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 16 | 1 |
| инцидента нет | 3 | 69 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.0 | None | 3 | 6.41 |
| flame | 17 | 1.0 | 0.889 | 0 | 0.0 |
| handheld | 2 | 1.0 | 1.0 | 0 | None |
| hard_negative | 44 | 0.0 | None | 3 | 5.42 |

Ошибки: пропусков 2, роликов с ложными 3 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| furg-case2_car | flame | `data/raw/furg/repo/case2_car.mp4` |
| kmu-flame3 | flame | `data/raw/kmu/flame/flame3.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp41 | cctv;hard_negative | [1.165] | `data/raw/d-fire/Videos/FP41.mp4` |
| dfire-fp42 | cctv;hard_negative | [1.536] | `data/raw/d-fire/Videos/FP42.mp4` |
| dfire-fp48 | cctv;hard_negative | [1.536] | `data/raw/d-fire/Videos/FP48.mp4` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.893 | 0.641 | 25 | 3 | 25 | 0 | 36.3 (на 0.689 ч) | 3.0 / 25.7 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 25 | 3 |
| инцидента нет | 22 | 39 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.694 | 0.893 | 11 | 46.88 |
| flame | 17 | 0.0 | None | 10 | 74.18 |
| handheld | 2 | 0.0 | None | 1 | 60.72 |
| hard_negative | 44 | 0.0 | None | 15 | 27.08 |

Ошибки: пропусков 3, роликов с ложными 22 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| dfire-vp13 | cctv | `data/raw/d-fire/Videos/VP13.mp4` |
| dfire-vp21 | cctv | `data/raw/d-fire/Videos/VP21.mp4` |
| dfire-vp7 | cctv | `data/raw/d-fire/Videos/VP7.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp24 | cctv;hard_negative | [23.0] | `data/raw/d-fire/Videos/FP24.mp4` |
| dfire-fp34 | cctv;hard_negative | [1.161] | `data/raw/d-fire/Videos/FP34.mp4` |
| dfire-fp35 | cctv;hard_negative | [1.158] | `data/raw/d-fire/Videos/FP35.mp4` |
| dfire-fp36 | cctv;hard_negative | [11.283] | `data/raw/d-fire/Videos/FP36.mp4` |
| dfire-fp37 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP37.mp4` |
| dfire-fp38 | cctv;hard_negative | [1.166] | `data/raw/d-fire/Videos/FP38.mp4` |
| dfire-fp4 | cctv;hard_negative | [3.0] | `data/raw/d-fire/Videos/FP4.mp4` |
| dfire-fp46 | cctv;hard_negative | [8.27] | `data/raw/d-fire/Videos/FP46.mp4` |
| dfire-fp47 | cctv;hard_negative | [1.154] | `data/raw/d-fire/Videos/FP47.mp4` |
| dfire-fp50 | cctv;hard_negative | [7.525] | `data/raw/d-fire/Videos/FP50.mp4` |
| dfire-fp6 | cctv;hard_negative | [3.0] | `data/raw/d-fire/Videos/FP6.mp4` |
| furg-barbecue | flame | [12.779] | `data/raw/furg/repo/barbecue.mp4` |
| furg-car1 | flame | [1.134] | `data/raw/furg/repo/Car1.mp4` |
| furg-car2 | flame | [1.134] | `data/raw/furg/repo/car2.mp4` |
| furg-car3 | flame | [1.134] | `data/raw/furg/repo/car3.mp4` |
