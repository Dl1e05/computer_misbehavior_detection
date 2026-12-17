# Оценка: fire / dev — 2026-12-02 20:57

Роликов: 89 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05, "person_mask": true}, "smoke": {"person_mask": true}}`
Модели: `ml-0.1.0/fire-yolo26n-v6-candidate/fire-mofn-0.1.0; ml-0.1.0/fire-yolo26n-v6-candidate/smoke-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.64 | 0.889 | 0.744 | 16 | 2 | 9 | 0 | 11.35 (на 0.793 ч) | 1.134 / 14.924 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 16 | 1 |
| инцидента нет | 9 | 63 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.0 | None | 7 | 14.96 |
| flame | 17 | 1.0 | 0.889 | 0 | 0.0 |
| handheld | 2 | 1.0 | 1.0 | 0 | None |
| hard_negative | 44 | 0.0 | None | 9 | 16.25 |

Ошибки: пропусков 2, роликов с ложными 9 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| furg-case2_car | flame | `data/raw/furg/repo/case2_car.mp4` |
| kmu-flame3 | flame | `data/raw/kmu/flame/flame3.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp11 | cctv;hard_negative | [1.5] | `data/raw/d-fire/Videos/FP11.mp4` |
| dfire-fp16 | cctv;hard_negative | [22.0] | `data/raw/d-fire/Videos/FP16.mp4` |
| dfire-fp24 | cctv;hard_negative | [4.5] | `data/raw/d-fire/Videos/FP24.mp4` |
| dfire-fp41 | cctv;hard_negative | [1.165] | `data/raw/d-fire/Videos/FP41.mp4` |
| dfire-fp42 | cctv;hard_negative | [1.163] | `data/raw/d-fire/Videos/FP42.mp4` |
| dfire-fp47 | cctv;hard_negative | [4.535] | `data/raw/d-fire/Videos/FP47.mp4` |
| dfire-fp48 | cctv;hard_negative | [1.536] | `data/raw/d-fire/Videos/FP48.mp4` |
| furg-coolerbot | hard_negative | [16.149] | `data/raw/furg/repo/coolerbot.mp4` |
| furg-rover | hard_negative | [24.024] | `data/raw/furg/repo/rover.mp4` |

## smoke / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.512 | 0.786 | 0.62 | 22 | 6 | 21 | 0 | 30.49 (на 0.689 ч) | 3.25 / 23.25 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 22 | 6 |
| инцидента нет | 21 | 40 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 62 | 0.667 | 0.786 | 11 | 46.88 |
| flame | 17 | 0.0 | None | 10 | 74.18 |
| handheld | 2 | 0.0 | None | 1 | 60.72 |
| hard_negative | 44 | 0.0 | None | 11 | 19.86 |

Ошибки: пропусков 6, роликов с ложными 21 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| dfire-vp13 | cctv | `data/raw/d-fire/Videos/VP13.mp4` |
| dfire-vp21 | cctv | `data/raw/d-fire/Videos/VP21.mp4` |
| dfire-vp4 | cctv | `data/raw/d-fire/Videos/VP4.mp4` |
| dfire-vp42 | cctv | `data/raw/d-fire/Videos/VP42.mp4` |
| dfire-vp7 | cctv | `data/raw/d-fire/Videos/VP7.mp4` |
| dfire-vp9 | cctv | `data/raw/d-fire/Videos/VP9.mp4` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| dfire-fp24 | cctv;hard_negative | [21.5] | `data/raw/d-fire/Videos/FP24.mp4` |
| dfire-fp30 | cctv;hard_negative | [3.5] | `data/raw/d-fire/Videos/FP30.mp4` |
| dfire-fp34 | cctv;hard_negative | [1.161] | `data/raw/d-fire/Videos/FP34.mp4` |
| dfire-fp35 | cctv;hard_negative | [1.158] | `data/raw/d-fire/Videos/FP35.mp4` |
| dfire-fp36 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP36.mp4` |
| dfire-fp37 | cctv;hard_negative | [1.162] | `data/raw/d-fire/Videos/FP37.mp4` |
| dfire-fp38 | cctv;hard_negative | [1.166] | `data/raw/d-fire/Videos/FP38.mp4` |
| dfire-fp4 | cctv;hard_negative | [8.0] | `data/raw/d-fire/Videos/FP4.mp4` |
| dfire-fp46 | cctv;hard_negative | [5.633] | `data/raw/d-fire/Videos/FP46.mp4` |
| dfire-fp47 | cctv;hard_negative | [1.154] | `data/raw/d-fire/Videos/FP47.mp4` |
| dfire-fp50 | cctv;hard_negative | [8.257] | `data/raw/d-fire/Videos/FP50.mp4` |
| furg-barbecue | flame | [12.779] | `data/raw/furg/repo/barbecue.mp4` |
| furg-car1 | flame | [1.134] | `data/raw/furg/repo/Car1.mp4` |
| furg-car2 | flame | [1.134] | `data/raw/furg/repo/car2.mp4` |
| furg-car3 | flame | [1.134] | `data/raw/furg/repo/car3.mp4` |
