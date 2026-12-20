#!/usr/bin/env bash
# Драка V9: вся GPU-часть одним заходом (FIGHT_V9.md). Ставит свой замок data/GPU_BUSY.txt и снимает его в конце,
# даже при ошибке. Каждый шаг докачивает недоделанное — прерванный запуск продолжает та же команда.
#   bash training/fight/run_v9_gpu.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/Scripts/python.exe
LOCK=data/GPU_BUSY.txt
if [ -f "$LOCK" ] && ! grep -q "fight-v9" "$LOCK"; then echo "видеокарта занята:"; cat "$LOCK"; exit 1; fi
printf "тема: драка (V9)\nзапущено: training/fight/run_v9_gpu.sh — признаки UCF, повторы, трассы UCF, K2\nначало: %s\nпрогноз: ~1.5 ч\nметка: fight-v9\n" "$(date '+%Y-%m-%d %H:%M')" > "$LOCK"
trap 'grep -q "fight-v9" "$LOCK" 2>/dev/null && rm -f "$LOCK"' EXIT
export PYTHONIOENCODING=utf-8
$PY training/fight/ucf_windows.py --ucf
$PY training/fight/ucf_windows.py --rwf-ref
$PY training/fight/ucf_windows.py --leaks
[ -f data/splits/fight_test_v5.txt ] || $PY training/fight/ucf_split.py --write
$PY training/fight/ucf_split.py > runs/fight/v9/split.txt          # обновляет и списки файлов (test уже заморожен)
$PY training/fight/trace_m3.py --files @runs/fight/v9/ucf_train_files.txt --name ucf_train --chunk 4
$PY training/fight/trace_m3.py --files @runs/fight/v9/ucf_test_files.txt --name ucf_test --chunk 4
$PY training/fight/analyze_v9.py scores
$PY training/fight/train_k2.py
echo "готово: дальше один раз — python training/fight/eval_v9.py --set ucf_test --list data/splits/fight_test_v5.txt"
