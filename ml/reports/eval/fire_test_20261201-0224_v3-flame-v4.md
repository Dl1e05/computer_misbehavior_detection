# Оценка: fire / test — 2026-12-01 02:24

Роликов: 27 (все); process_fps 8.0; удержание последнего кадра 0.0 с; окно совпадения [начало − 1.0 с, конец + 2.0 с].
Правила: `{"fire": {"window_runs": 5, "min_hits": 4, "clear_s": 10, "classes": ["fire"], "min_conf": 0.25, "flicker": false, "flicker_min": 0.05}}`
Модели: `ml-0.1.0/fire-yolo26n-v4-rejected/fire-mofn-0.1.0`

## fire / detection

| precision | recall | F1 | TP | FN | FP | дубли | ложных в час | задержка p50 / p95, с |
|---|---|---|---|---|---|---|---|---|
| 0.833 | 0.909 | 0.87 | 10 | 1 | 2 | 0 | 12.32 (на 0.162 ч) | 1.134 / 2.711 |

Клипы (confusion matrix):

| | событие было | события не было |
|---|---|---|
| инцидент есть | 10 | 1 |
| инцидента нет | 2 | 14 |

По сценам:

| тег | роликов | precision | recall | FP | ложных в час |
|---|---|---|---|---|---|
| flame | 11 | 1.0 | 0.909 | 0 | None |
| fs_fire | 27 | 0.833 | 0.909 | 2 | 12.32 |
| hard_negative | 16 | 0.0 | None | 2 | 12.32 |

Ошибки: пропусков 1, роликов с ложными 2 (полный список — в .json).

| пропуск | теги | файл |
|---|---|---|
| fs-fire-posvideo7 | fs_fire;flame | `data/raw/firesense/fire/pos/posVideo7.876.avi` |

| ложное | теги | моменты, с | файл |
|---|---|---|---|
| fs-fire-negsvideo2 | fs_fire;hard_negative | [5.7] | `data/raw/firesense/fire/neg/negsVideo2.859.avi` |
| fs-fire-negsvideo8 | fs_fire;hard_negative | [23.257] | `data/raw/firesense/fire/neg/negsVideo8.865.avi` |
