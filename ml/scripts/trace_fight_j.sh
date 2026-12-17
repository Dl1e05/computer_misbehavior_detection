#!/usr/bin/env bash
# M3 J, шаг 1 (FIGHT_UBI.md «M3 J»): трассы эпизодов M2 1.0.0 — ~8–9 ч всего, можно прерывать (Ctrl+C) и
# запускать снова той же командой: готовые ролики пропускаются. Порядок: сначала dev (по ним проверка симулятора).
#   bash scripts/trace_fight_j.sh
set -eo pipefail
for s in ubi_dev meva_dev rwf meva_mine ubi_train; do
  python training/fight/trace_m3.py --set "$s" 2>&1 | grep -v -E "ByteTrack|iou_threshold|variable_dt|^\s*$"
done
python training/fight/train_j.py --check
