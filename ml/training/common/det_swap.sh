#!/bin/bash
# Очередь DET_SWAP: падение n, s, затем драка n, s. Метка GPU ставится на каждый этап отдельно; готовые ролики не повторяются.
cd "$(dirname "$0")/../.." || exit 1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4          # как torch_threads: 4 на узле; без этого процесс занимал 15 ядер
LOCK=data/GPU_BUSY.txt; TAG="det-swap-$$"; LOG=runs/det_swap
trap 'grep -q "$TAG" $LOCK 2>/dev/null && rm -f $LOCK' EXIT
stage() {                                              # модель, задача, прогноз
  while :; do
    if [ ! -e $LOCK ] && ( set -o noclobber; printf 'тема: драка и падение с другим детектором (DET_SWAP)\nзапущено: %s, %s\nначало: %s\nпрогноз: %s\npid-метка: %s\n' "$1" "$2" "$(date '+%F %H:%M')" "$3" "$TAG" > $LOCK ) 2>/dev/null; then break; fi
    sleep 20
  done
  for try in 1 2 3; do
    .venv/Scripts/python training/common/det_swap.py trace "$1" "$2" >> "$LOG/$1_$2.log" 2>&1; code=$?
    echo "$(date '+%H:%M') $1 $2: код $code"
    [ $code = 0 ] && break
    sleep 30
  done
  rm -f $LOCK
  sleep 45                                             # окно для других сессий
  return $code
}
[ "$1" = fight ] || { stage yolo26n fall "1 ч" && stage yolo26s fall "1 ч"; } || exit 1
stage yolo26n fight "2 ч" && stage yolo26s fight "2 ч" && echo ГОТОВО
