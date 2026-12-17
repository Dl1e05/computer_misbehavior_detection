# Оценка: fight / test — 2026-12-02 23:25

Роликов: 400 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {"scorer": "skeleton", "scorer_params": {"weights": "weights/fight_skeleton_m2_v2.pt"}, "solo": true, "suspect_thr": 0.807, "confirm_scorer": "video_model", "confirm_scorer_params": {"weights": "weights/fight_video_m3_v1.pt"}, "confirm_thr": 0.9266}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-heur-0.1.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.706 | 0.71 | 0.708 | 142 | 58 | 59 | 42 | 212.4 (на 0.278 ч) | 1.133 / 4.267 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 142 | 58 |
| инцидента нет | 46 | 154 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 400 | 0.706 | 0.71 | 59 | 212.4 |

Ошибки: пропусков 58, роликов с ложными 46 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-6532cc3d2c | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_0.avi` |
| rwf-512c559c6f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_0.avi` |
| rwf-e8a398cd0b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_1.avi` |
| rwf-d4923b9f26 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_3.avi` |
| rwf-498ec3a504 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_0.avi` |
| rwf-bb5321d5be | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_4.avi` |
| rwf-97c59753ca | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_0.avi` |
| rwf-218788b337 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_2.avi` |
| rwf-bf34290c73 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_3.avi` |
| rwf-682405a60b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_0.avi` |
| rwf-77c7380707 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_1.avi` |
| rwf-d4abde6cec | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_2.avi` |
| rwf-aae4c0ad40 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_3.avi` |
| rwf-ce07b8d76c | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_4.avi` |
| rwf-678c26d125 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_5.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-7032dcb061 | cctv | [0.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/2lrARl7utL4_2.avi` |
| rwf-ea8e61d7cb | cctv | [0.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/2qFnVnnZ_0.avi` |
| rwf-c47155abb6 | cctv | [4.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/39BFeYnbu-I_0.avi` |
| rwf-0d3837b1f8 | cctv | [3.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/6doZoiaG9PM_1.avi` |
| rwf-b55ba1a238 | cctv | [4.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/7gLKFV5voOg_0.avi` |
| rwf-a3916898be | cctv | [1.133] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/8s3rES1a_0.avi` |
| rwf-505afe29de | cctv | [1.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/8tWVjrUW_0.avi` |
| rwf-9d3d82cf6f | cctv | [0.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/bW2vHhYbzHM_1.avi` |
| rwf-973d9030dc | cctv | [1.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/cw8fPfUL_0.avi` |
| rwf-ab931e8b7c | cctv | [0.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/EFv961C5RgY_0.avi` |
| rwf-bcb7d9b12f | cctv | [0.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/F6kgeh23_0.avi` |
| rwf-57a37f9ae2 | cctv | [0.767, 4.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/Fds7C6sp_0.avi` |
| rwf-fe9e04c8a8 | cctv | [1.633] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/I-QiUMPTWNE_2.avi` |
| rwf-97f39a439f | cctv | [0.5, 1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/I3rTHE3L_0.avi` |
| rwf-4d49a81d06 | cctv | [0.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/IMA4zYs83Lo_0.avi` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.979 | 0.475 | 0.64 | 95 | 105 | 2 | 17 | 7.2 (на 0.278 ч) | 2.0 / 4.377 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 95 | 105 |
| инцидента нет | 2 | 198 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 400 | 0.979 | 0.475 | 2 | 7.2 |

Ошибки: пропусков 105, роликов с ложными 2 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-6532cc3d2c | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_0.avi` |
| rwf-512c559c6f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_0.avi` |
| rwf-e8a398cd0b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_1.avi` |
| rwf-beceab02c4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_2.avi` |
| rwf-d4923b9f26 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_3.avi` |
| rwf-498ec3a504 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_0.avi` |
| rwf-64abb39bb1 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_1.avi` |
| rwf-8eb418983f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_2.avi` |
| rwf-bb5321d5be | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_4.avi` |
| rwf-97c59753ca | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_0.avi` |
| rwf-1db6c45d87 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_1.avi` |
| rwf-218788b337 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_2.avi` |
| rwf-bf34290c73 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/48J5lk4QcpE_3.avi` |
| rwf-682405a60b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_0.avi` |
| rwf-77c7380707 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/6Rl7q_kXYbg_1.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-ab931e8b7c | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/EFv961C5RgY_0.avi` |
| rwf-cbb2161979 | cctv | [3.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/ngv36FBY_0.avi` |
