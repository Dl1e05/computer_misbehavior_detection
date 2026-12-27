#!/usr/bin/env bash
# Обучение скелетной модели: все данные, без HARE, без поиска пропавшего. Готовые веса пропускаются.
set -e
PY=.venv/Scripts/python
export PYTHONIOENCODING=utf-8
[ -f weights/fall/v5_a.pt ]        || $PY training/fall/train_v5.py --name v5_a
[ -f weights/fall/v5_a_nohare.pt ] || $PY training/fall/train_v5.py --name v5_a_nohare --no-hare
[ -f weights/fall/v5_a_raw.pt ]    || $PY training/fall/train_v5.py --name v5_a_raw --raw
