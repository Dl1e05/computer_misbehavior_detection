# Оценка: fire / dev — 2026-12-02 20:45

Роликов: 89 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05, "person_mask": true}, "smoke": {"person_mask": true}}`
Модели: `ml-0.1.0/fire-yolo26n-v7-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v7-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.762 | 0.889 | 0.821 | 16 | 2 | 5 | 0 | 6.3 (на 0.793 ч) | 1.134 / 12.971 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 16 | 1 |
| инцидента нет | 5 | 67 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.0 | None | 4 | 8.55 |
| flame | 17 | 1.0 | 0.889 | 0 | 0.0 |
| handheld | 2 | 1.0 | 1.0 | 0 | None |
| hard_negative | 44 | 0.0 | None | 5 | 9.03 |

Ошибки: пропусков 2, роликов с ложными 5 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| furg-case2_car | flame | `data/raw/furg/repo/case2_car.mp4` |
| kmu-flame3 | flame | `data/raw/kmu/flame/flame3.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp11 | cctv;hard_negative | [5.5] | `data/raw/d-fire/Videos/FP11.mp4` |
| dfire-fp41 | cctv;hard_negative | [1.165] | `data/raw/d-fire/Videos/FP41.mp4` |
| dfire-fp42 | cctv;hard_negative | [1.163] | `data/raw/d-fire/Videos/FP42.mp4` |
| dfire-fp48 | cctv;hard_negative | [3.03] | `data/raw/d-fire/Videos/FP48.mp4` |
| furg-coolerbot | hard_negative | [16.517] | `data/raw/furg/repo/coolerbot.mp4` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.411 | 0.821 | 0.548 | 23 | 5 | 33 | 1 | 47.91 (на 0.689 ч) | 1.5 / 18.85 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 23 | 5 |
| инцидента нет | 28 | 33 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.575 | 0.821 | 17 | 72.45 |
| flame | 17 | 0.0 | None | 12 | 89.02 |
| handheld | 2 | 0.0 | None | 1 | 60.72 |
| hard_negative | 44 | 0.0 | None | 21 | 37.91 |

Ошибки: пропусков 5, роликов с ложными 28 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| dfire-vp13 | cctv | `data/raw/d-fire/Videos/VP13.mp4` |
| dfire-vp21 | cctv | `data/raw/d-fire/Videos/VP21.mp4` |
| dfire-vp4 | cctv | `data/raw/d-fire/Videos/VP4.mp4` |
| dfire-vp7 | cctv | `data/raw/d-fire/Videos/VP7.mp4` |
| dfire-vp9 | cctv | `data/raw/d-fire/Videos/VP9.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp16 | cctv;hard_negative | [22.5] | `data/raw/d-fire/Videos/FP16.mp4` |
| dfire-fp17 | cctv;hard_negative | [13.0] | `data/raw/d-fire/Videos/FP17.mp4` |
| dfire-fp24 | cctv;hard_negative | [22.0] | `data/raw/d-fire/Videos/FP24.mp4` |
| dfire-fp3 | cctv;hard_negative | [11.0] | `data/raw/d-fire/Videos/FP3.mp4` |
| dfire-fp34 | cctv;hard_negative | [1.161] | `data/raw/d-fire/Videos/FP34.mp4` |
| dfire-fp35 | cctv;hard_negative | [1.158] | `data/raw/d-fire/Videos/FP35.mp4` |
| dfire-fp36 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP36.mp4` |
| dfire-fp37 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP37.mp4` |
| dfire-fp38 | cctv;hard_negative | [1.166] | `data/raw/d-fire/Videos/FP38.mp4` |
| dfire-fp4 | cctv;hard_negative | [9.0] | `data/raw/d-fire/Videos/FP4.mp4` |
| dfire-fp46 | cctv;hard_negative | [10.148, 64.884] | `data/raw/d-fire/Videos/FP46.mp4` |
| dfire-fp47 | cctv;hard_negative | [1.154] | `data/raw/d-fire/Videos/FP47.mp4` |
| dfire-fp48 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP48.mp4` |
| dfire-fp50 | cctv;hard_negative | [7.125] | `data/raw/d-fire/Videos/FP50.mp4` |
| dfire-fp6 | cctv;hard_negative | [3.0, 29.0] | `data/raw/d-fire/Videos/FP6.mp4` |
