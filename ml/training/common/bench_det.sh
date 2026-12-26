#!/bin/bash
# Очередь: ждёт свободную видеокарту (data/GPU_BUSY.txt), затем yolo26n и yolo26s по очереди (n s s n), потом толпа.
cd "$(dirname "$0")/../.." || exit 1
LOCK=data/GPU_BUSY.txt; TAG="person-det-$$"; OUT=runs/person_det/bench
for i in $(seq 1 1440); do
  if [ ! -e $LOCK ]; then
    sleep 20                                     # вдруг сессия сразу ставит следующую задачу
    if ( set -o noclobber; printf 'тема: поиск людей (PERSON_DET)\nзапущено: скорость yolo26n и yolo26s, 6 прогонов\nначало: %s\nпрогноз: 12 мин\npid-метка: %s\n' "$(date '+%F %H:%M')" "$TAG" > $LOCK ) 2>/dev/null; then break; fi
  fi
  sleep 15
done
grep -q "$TAG" $LOCK 2>/dev/null || { echo "видеокарта так и не освободилась"; exit 2; }
trap 'grep -q "$TAG" $LOCK 2>/dev/null && rm -f $LOCK' EXIT
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv,noheader > $OUT/before.txt
run() { nvidia-smi --query-gpu=temperature.gpu --format=csv,noheader; .venv/Scripts/python training/common/bench_det.py "$1" --cams 4 --fast --threads 4 --dur 60 "${@:3}" > "$OUT/$2.txt" 2>&1; echo "$2: код $?"; }
PART=${1:-all}                                    # demo | hall | all
if [ $PART != hall ]; then run yolo26n demo_n1; run yolo26s demo_s1; run yolo26s demo_s2; run yolo26n demo_n2; fi
if [ $PART != demo ]; then run yolo26n hall_n --src data/demo/cam-hall.mp4; run yolo26s hall_s --src data/demo/cam-hall.mp4; fi
grep -h "детектор:\|ИТОГ\|мс на кадр" $OUT/demo_*.txt $OUT/hall_*.txt
