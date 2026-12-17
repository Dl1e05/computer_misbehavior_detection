#!/usr/bin/env bash
# M3 J2, проверочный прогон на dev (FIGHT_UBI.md «M3 J»): настоящий конвейер с J — должен совпасть с симуляцией.
#   bash scripts/eval_fight_j2.sh <confirm_thr>     (~2 ч; порог печатает train_j2.py)
set -eo pipefail
THR=${1:?confirm_thr}; HITS=1
J=(--set "fight.confirm_scorer_params={weights: weights/fight_video_m3_j2.pt}" --set fight.confirm_thr=$THR
   --set fight.confirm_hits=$HITS)
run() { python scripts/eval_events.py --task fight "$@" 2>&1 | grep -v -E "ByteTrack|iou_threshold|variable_dt"; }
run --videos data/splits/fight_ubi_dev.txt --tag ubidev-J2 "${J[@]}"
run --label negative --videos data/splits/fight_meva_dev_v2.txt --tag mevadev-J2 "${J[@]}"
