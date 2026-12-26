#!/bin/bash
# Сторож, затем запись для FIGHT_SCAN_PAIRS: bash training/fight/scan_pairs.sh [--limit N]. Готовые ролики не повторяются.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
LOCK=data/GPU_BUSY.txt; TAG="fight-scan-$$"; LOG=runs/fight/scan; mkdir -p $LOG
trap 'grep -q "$TAG" $LOCK 2>/dev/null && rm -f $LOCK' EXIT
.venv/Scripts/python training/fight/scan_pairs.py guard > $LOG/guard.log 2>&1 || { echo "сторож не пустил"; tail -5 $LOG/guard.log; exit 1; }
tail -1 $LOG/guard.log
until [ ! -e $LOCK ] && ( set -o noclobber; printf 'тема: драка, ступень 2 по близким парам (FIGHT_SCAN_PAIRS)\nначало: %s\nпрогноз: 2 ч\npid-метка: %s\n' "$(date '+%F %H:%M')" "$TAG" > $LOCK ) 2>/dev/null; do sleep 20; done
for part in fights normal; do
  for try in 1 2 3; do
    .venv/Scripts/python training/fight/scan_pairs.py trace --part $part "$@" >> $LOG/$part.log 2>&1; code=$?
    echo "$(date '+%H:%M') $part: код $code"
    [ $code = 0 ] && break
    sleep 20
  done
  [ $code = 0 ] || exit $code
done
echo ГОТОВО
