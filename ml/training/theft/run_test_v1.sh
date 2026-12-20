#!/usr/bin/env bash
# Финальный test темы «предметы» (OBJECTS_V1.md, приёмка записана до прогона). Запускается ОДИН раз, из ml/.
set -euo pipefail
export PYTHONIOENCODING=utf-8
[ -e reports/eval/objects_rules_test_new.json ] && { echo "test уже прогонялся"; exit 1; }
PY=.venv/Scripts/python.exe
$PY -u training/objects/eval_recall.py --split test --weights weights/yolo26n.pt --modes 640 --tag old
$PY -u training/objects/eval_recall.py --split test --weights weights/yolo26x.pt --modes 1280 --tag new
$PY -u training/theft/trace_objects.py --sets meva_test,theft_test,yt_test --weights weights/yolo26x.pt --imgsz 1280 --hz 2 --tag x1280
$PY -u training/theft/taken_synth.py --tag x1280 --sets meva_test,theft_test --split test --per-clip 6
$PY -u training/theft/trace_objects.py --sets synth_test --weights weights/yolo26x.pt --imgsz 1280 --hz 2 --tag x1280
$PY -u training/theft/replay.py --tag x1280 --variants training/theft/variants_test.json --sets synth_test,meva_test,theft_test,yt_test --out test_new
$PY -u training/theft/trace_objects.py --sets meva_test,theft_test,yt_test --weights weights/yolo26n.pt --imgsz 640 --hz 8 --tag n640
$PY -u training/theft/replay.py --tag n640 --variants training/theft/variants_test_old.json --sets meva_test,theft_test,yt_test --out test_old
echo ВСЁ
