# Данные для оценки (D1)

Сгенерировано `scripts/make_splits.py`. dev — настраиваем пороги; test — заморожен, смотрим один раз в конце (ТЗ 5.2). Делим по группам (человек/сцена), а не по кадрам.

| задача | split | роликов | с инцидентом | без | интервалов | часов видео | источники |
|---|---|---|---|---|---|---|---|
| fall | dev | 57 | 30 | 27 | 30 | 0.09 | urfall |
| fall | test | 43 | 30 | 13 | 30 | 0.05 | urfall |
| fight | dev | 1874 | 837 | 1037 | 851 | 17.42 | meva, rwf2000, ubi |
| fight | test | 802 | 345 | 457 | 381 | 12.80 | meva, rwf2000, scf, ubi |
| fire | dev | 121 | 45 | 76 | 46 | 3.59 | dfire, furg, kmu, meva |
| fire | test | 122 | 51 | 71 | 54 | 2.91 | dfire, firesense, furg, kmu, meva |

## Теги (сцены)

| задача | тег | роликов |
|---|---|---|
| fall | adl | 40 |
| fall | adl_lying | 16 |
| fall | overhead | 30 |
| fall | side | 70 |
| fight | cctv | 2257 |
| fight | handheld | 26 |
| fight | indoor | 40 |
| fight | low_conf | 9 |
| fight | meva | 56 |
| fight | night | 9 |
| fight | outdoor | 16 |
| fight | scf | 201 |
| fight | ubi | 419 |
| fire | cctv | 156 |
| fire | flame | 33 |
| fire | fs_fire | 27 |
| fire | fs_smoke | 22 |
| fire | handheld | 5 |
| fire | hard_negative | 91 |
| fire | indoor | 40 |
| fire | meva | 56 |
| fire | outdoor | 16 |
| fire | smoke | 13 |

## Лицензии

- **dfire** — D-Fire: см. LICENSE репозитория gaiasd/DFireDataset
- **firesense** — FIRESENSE (CERTH, Bilkent), Zenodo 836749: CC BY 4.0
- **furg** — FURG Fire Dataset: CC0 1.0
- **kmu** — KMU CVPR Lab: только академические исследования (copyright KMU CVPR Lab)
- **meva** — MEVA (Kitware/IARPA DIVA, mevadata.org): CC BY 4.0
- **rwf2000** — RWF-2000: только исследования, без распространения и изменений (условия авторов)
- **scf** — Surveillance Camera Fight (Akti et al. 2019, github seymanurakti/fight-detection-surv-dataset): MIT; клипы с YouTube
- **ubi** — UBI-Fights (SOCIA Lab, Univ. Beira Interior; копия Kaggle): только исследования; интервалы — наши
- **urfall** — CC BY-NC-SA 4.0 (только некоммерческое)

## Ограничения

- Всё это публичные клипы с чужих камер. Метрики на них — не метрики на камерах стенда: финальный test должен включать постановочные съёмки (D4, `docs/shooting_plan.md`).
- UR Fall: клипы обрываются через 0.1–2 с после падения, а правило ждёт `still_s` неподвижности — при оценке последний кадр удерживается (`--hold-s`, «человек продолжает лежать»).
- RWF-2000 и D-Fire Videos размечены на уровне клипа (весь клип — инцидент или нет).
- Зона: готовой разметки нет — ручная разметка в `data/annotations/manual.csv`.
