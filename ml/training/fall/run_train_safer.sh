#!/usr/bin/env bash
# Новая модель на SAFER (FALL_V6.md, раздел 9): уменьшить кадр -> записать скелеты. Частями: видеокарту и память между частями отдаём,
# прерванное продолжается с готового места. Обучение — отдельно, train_safer.py. Лабораторный тест не запускает.
cd "$(dirname "$0")/../.." || exit 1
export PYTHONIOENCODING=utf-8
P=.venv/Scripts/python; N=$(wc -l < data/splits/safer_train_records.txt); L=runs/fall/safer_train
for i in $(seq 1 12); do
  FALL_MIN_MB=2000 bash training/fall/gpu_run.sh "SAFER, обучение: уменьшение кадра, часть $i" "10 мин" \
    $P training/fall/safer_prep.py proxy --part train --minutes 8 | tee $L/proxy_last.log
  grep -q "осталось 0, .* 0$" $L/proxy_last.log && break
done
grep -q "осталось 0, .* 0$" $L/proxy_last.log || { echo "СТОП: кадры не готовы"; exit 1; }
$P training/fall/train_safer.py list || exit 1
want=$(( $(wc -l < data/splits/safer_train_videos.csv) - 1 ))
for i in $(seq 1 40); do
  # по 16 роликов: каждая часть — отдельный процесс
  FALL_MIN_MB=2800 bash training/fall/gpu_run.sh "SAFER, обучение: скелеты, часть $i" "10 мин" \
    $P training/fall/trace_v5.py --role train --list data/splits/safer_train_videos.csv --no-frames --limit 16 | tee $L/trace_last.log
  grep -q "к записи: 0 " $L/trace_last.log && break
done
have=$(tail -n +2 data/splits/safer_train_videos.csv | cut -d, -f1 | while read -r v; do [ -e "data/processed/fall/trace_v5/$v.npz" ] && echo 1; done | wc -l)
echo "записей $N, скелеты: $have из $want"; [ "$have" = "$want" ] && echo "СКЕЛЕТЫ ГОТОВЫ"
