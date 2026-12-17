# Оценка: fight / test — 2026-12-02 23:18

Роликов: 400 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fight": {}}`
Модели: `ml-0.1.0/yolo26n-det-1.0.0/bytetrack-1.0/yolo26n-pose-1.0.0/fight-heur-0.1.0`

## fight / suspicion

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.735 | 0.125 | 0.214 | 25 | 175 | 9 | 0 | 32.4 (на 0.278 ч) | 2.267 / 4.5 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 25 | 175 |
| инцидента нет | 9 | 191 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 400 | 0.735 | 0.125 | 9 | 32.4 |

Ошибки: пропусков 175, роликов с ложными 9 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-283800dd78 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_3.avi` |
| rwf-b5f94a649d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_4.avi` |
| rwf-512c559c6f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_0.avi` |
| rwf-e8a398cd0b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_1.avi` |
| rwf-beceab02c4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_2.avi` |
| rwf-d4923b9f26 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_3.avi` |
| rwf-498ec3a504 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_0.avi` |
| rwf-9529c9cdbf | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_4.avi` |
| rwf-59d6ac45fd | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_5.avi` |
| rwf-f35dcaf6cd | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_0.avi` |
| rwf-e3276862d4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_1.avi` |
| rwf-8eb418983f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_2.avi` |
| rwf-20584b52fe | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_3.avi` |
| rwf-bb5321d5be | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_4.avi` |
| rwf-aa20a03a8b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/39BFeYnbu-I_5.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| rwf-ab931e8b7c | cctv | [4.0] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/EFv961C5RgY_0.avi` |
| rwf-7b2297e812 | cctv | [1.267] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/etyiEs3j8x8_2.avi` |
| rwf-c7a1b75961 | cctv | [1.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/fO2vb61DcUk_0.avi` |
| rwf-9639b85744 | cctv | [1.5] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/fO2vb61DcUk_1.avi` |
| rwf-fe9e04c8a8 | cctv | [4.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/I-QiUMPTWNE_2.avi` |
| rwf-faa1b7f572 | cctv | [4.4] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/nVdn1krnTCQ_0.avi` |
| rwf-088768b07d | cctv | [3.9] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/tf_X7GtOGyE_1.avi` |
| rwf-effa3c4524 | cctv | [1.767] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/UoS3KEYq_0.avi` |
| rwf-4a4a705cd5 | cctv | [4.633] | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_NonFight/VVQBImyG_0.avi` |

## fight / confirmation

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| None | 0.0 | 0.0 | 0 | 200 | 0 | 0 | 0.0 (на 0.278 ч) | None / None |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 0 | 200 |
| инцидента нет | 0 | 200 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| cctv | 400 | None | 0.0 | 0 | 0.0 |

Ошибки: пропусков 200, роликов с ложными 0 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| rwf-6532cc3d2c | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_0.avi` |
| rwf-b87f4c72aa | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_1.avi` |
| rwf-7e85b9090b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_2.avi` |
| rwf-283800dd78 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_3.avi` |
| rwf-b5f94a649d | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/0Ow4cotKOuw_4.avi` |
| rwf-512c559c6f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_0.avi` |
| rwf-e8a398cd0b | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_1.avi` |
| rwf-beceab02c4 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_2.avi` |
| rwf-d4923b9f26 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1Kbw1bUw_3.avi` |
| rwf-498ec3a504 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_0.avi` |
| rwf-64abb39bb1 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_1.avi` |
| rwf-6d58921583 | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_2.avi` |
| rwf-56640c699f | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_3.avi` |
| rwf-9529c9cdbf | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_4.avi` |
| rwf-59d6ac45fd | cctv | `data/raw/rwf2000/RWF-2000/RWF-2000/val/Val_Fight/1MVS2QPWbHc_5.avi` |
