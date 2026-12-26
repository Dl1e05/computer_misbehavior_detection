#!/usr/bin/env bash
# SAFER, часть home или lab: дождаться уменьшенных роликов -> замок видеокарты -> сверка на dev -> ОДИН прогон.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1
PY=.venv/Scripts/python; P=${1:-home}
if [ "$2" = inner ]; then
  $PY training/fall/test_safer.py --smoke 24 || { echo "СВЕРКА НЕ СОШЛАСЬ, test не запускали"; exit 3; }
  exec $PY training/fall/test_safer.py --part "$P" --final
fi
case $P in home) n=30;; lab) n=135;; *) echo "часть: home или lab"; exit 1;; esac
until [ "$(ls data/processed/fall/safer/$P/*.mp4 | grep -vc part)" -ge "$n" ]; do sleep 10; done
$PY training/fall/safer_prep.py proxy --part "$P" | tail -1 | tee /dev/stderr | grep -q "осталось 0, .*: 0$" || { echo "уменьшенные ролики не сошлись"; exit 2; }
exec bash training/fall/gpu_run.sh "SAFER $P: сверка на dev и один test падений" "около 1-1.5 ч" bash training/fall/run_safer.sh "$P" inner
