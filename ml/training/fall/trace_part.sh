#!/usr/bin/env bash
# Одна короткая часть записи скелетов SAFER: trace_part.sh <роликов>. Своя видеокарта (gpu_run.sh) и предохранитель по памяти:
# два замера подряд меньше 250 МБ — останавливаем СВОЙ процесс; готовые ролики сохранены, следующая часть продолжит.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if [ "$2" = inner ]; then
  .venv/Scripts/python training/fall/trace_v5.py --role train --list "${TRACE_LIST:-data/splits/safer_train_videos.csv}" --no-frames --limit "$1" > runs/fall/safer_train/trace_last.log 2>&1 &
  p=$!; low=0; min=99999
  while kill -0 $p 2>/dev/null; do
    sleep 8
    f=$(powershell.exe -NoProfile -Command "[int]((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1024)" | tr -d '\r')
    [ "$f" -lt "$min" ] && min=$f
    if [ "$f" -lt 250 ]; then low=$((low+1)); else low=0; fi
    [ $low -ge 2 ] && { echo "ПРЕДОХРАНИТЕЛЬ: свободно $f МБ"; kill $p; }
  done
  wait $p; rc=$?; echo "меньше всего свободно: $min МБ"; exit $rc
fi
FALL_MIN_MB=2200 bash training/fall/gpu_run.sh "падение: скелеты, $1 роликов" "${TRACE_ETA:-9 мин}" bash training/fall/trace_part.sh "$1" inner
grep -aE "к записи|ход|Error|ГОТОВО" runs/fall/safer_train/trace_last.log | tail -3
L="${TRACE_LIST:-data/splits/safer_train_videos.csv}"; echo "готово скелетов: $(tail -n +2 "$L" | cut -d, -f1 | while read -r v; do [ -e "data/processed/fall/trace_v5/$v.npz" ] && echo 1; done | wc -l) из $(($(wc -l < "$L")-1))"
