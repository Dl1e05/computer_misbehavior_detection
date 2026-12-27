#!/usr/bin/env bash
# Видео-модель: признаки Swin3D-T (готовые ролики пропускаются), затем голова.
set -e
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python
$PY training/fall/video_v5.py feats --gate v5_a
[ -f weights/fall/v5_b.pt ] || $PY training/fall/video_v5.py train --name v5_b --gate v5_a
