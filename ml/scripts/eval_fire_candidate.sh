#!/usr/bin/env bash
# Три замера dev для кандидата огня/дыма (FIRE_V7.md): пламя + дым VP (89 роликов fire_dev_core_v7),
# ложные на RWF measure, ложные на MEVA dev. Лишние строки ByteTrack не печатаем.
#
#   bash scripts/eval_fire_candidate.sh weights/fire_yolo26n_v7.pt fire-yolo26n-v7-candidate v7pm \
#        --set fire.person_mask=true --set smoke.person_mask=true
#   bash scripts/eval_fire_candidate.sh - - v2pm --set ...      # "-" — веса из app.yaml (1.0.0)
set -eo pipefail
W=$1; V=$2; T=$3; shift 3
FW=(); [ "$W" != "-" ] && FW=(--fire-weights "$W" --fire-version "$V")
run() { python scripts/eval_events.py "$@" "${FW[@]}" 2>&1 | grep -v "ByteTrack:"; }
run --task fire --rule fire,smoke --videos data/splits/fire_dev_core_v7.txt --tag "$T-flame" "$@"
run --task fight --label negative --rule fire,smoke --videos data/splits/fire_rwf_measure_v2.txt --tag "fire-$T-measure" "$@"
run --task fire --label negative --rule fire,smoke --videos data/splits/fire_meva_dev_v7.txt --tag "$T-meva" "$@"
