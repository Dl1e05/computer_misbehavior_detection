#!/bin/bash
# Скорость узла: K и K + пары (FIGHT_SCAN_PAIRS.md). repeat_s 0 — худший случай: после тревоги камера продолжает считать.
cd "$(dirname "$0")/../.." || exit 1
LOCK=data/GPU_BUSY.txt; TAG="fight-scan-bench-$$"; OUT=runs/fight/scan/bench; mkdir -p $OUT
( set -o noclobber; printf 'тема: драка, скорость с проверкой пар\nначало: %s\nпрогноз: 7 мин\npid-метка: %s\n' "$(date '+%F %H:%M')" "$TAG" > $LOCK ) 2>/dev/null || { echo "видеокарта занята"; cat $LOCK; exit 2; }
trap 'grep -q "$TAG" $LOCK 2>/dev/null && rm -f $LOCK' EXIT
PAIRS="--set-fight scan_every_s=1 --set-fight scan_groups=2 --set-fight scan_pairs=true"
run() { .venv/Scripts/python training/fall/bench_v5.py --rules new --cams 4 --fast --threads 4 --dur 60 --set-fight repeat_s=0 "${@:2}" > "$OUT/$1.txt" 2>&1; echo "== $1: код $?"; grep "ИТОГ\|мс на кадр\|ступень 2\|правило fight: update" "$OUT/$1.txt"; }
HALL="--src data/demo/cam-hall.mp4"
run demo_pairs $PAIRS; run hall_pairs $HALL $PAIRS; run demo_k; run hall_k $HALL
