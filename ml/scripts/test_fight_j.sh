#!/usr/bin/env bash
# Гейт test (FIGHT_UBI.md «M3 J»): fight_test_v3 ОДИН раз — 1.0.0 и J (mlp_fuse, hits 1, порог с dev). ~2.5–3 ч.
#   bash scripts/test_fight_j.sh
set -eo pipefail
J=(--set "fight.confirm_scorer_params={weights: weights/fight_video_m3_j.pt}" --set fight.confirm_thr=0.87359
   --set fight.confirm_hits=1)
run() { python scripts/eval_events.py --task fight --split test --videos data/splits/fight_test_v3.txt "$@" 2>&1 \
        | grep -v -E "ByteTrack|iou_threshold|variable_dt"; }
run --tag v3test-1.0.0
run --tag v3test-J "${J[@]}"
