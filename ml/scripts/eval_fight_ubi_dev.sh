#!/usr/bin/env bash
# Замеры dev драки по событиям (FIGHT_UBI.md, «M3 v8»): 1.0.0, F и кандидат I на UBI dev (242 видео, 12.5 ч),
# кандидат I — ещё на MEVA dev (ложные на обычных камерах в зданиях). Лишние строки ByteTrack не печатаем.
#
#   bash scripts/eval_fight_ubi_dev.sh            # все 4 прогона подряд (~3–5 ч на 4060 Laptop)
#   bash scripts/eval_fight_ubi_dev.sh I          # только кандидат I (UBI dev + MEVA dev)
set -eo pipefail
WHICH=${1:-all}
run() { python scripts/eval_events.py --task fight "$@" 2>&1 | grep -v "ByteTrack:"; }
SCAN=(--set fight.scan_every_s=1 --set fight.scan_groups=2 --set fight.scan_full=true)
F=(--set "fight.confirm_scorer_params={weights: weights/fight_video_m3_v5m_mlp.pt}" --set fight.confirm_thr=0.9213)
I=(--set "fight.confirm_scorer_params={weights: weights/fight_video_m3_v8_lin.pt}" --set fight.confirm_thr=0.7555)
if [ "$WHICH" = all ] || [ "$WHICH" = base ]; then
  run --videos data/splits/fight_ubi_dev.txt --tag ubidev-1.0.0
  run --videos data/splits/fight_ubi_dev.txt --tag ubidev-F "${F[@]}" "${SCAN[@]}"
fi
if [ "$WHICH" = all ] || [ "$WHICH" = I ]; then
  run --videos data/splits/fight_ubi_dev.txt --tag ubidev-I "${I[@]}" "${SCAN[@]}"
  run --label negative --videos data/splits/fight_meva_dev_v2.txt --tag mevadev-I "${I[@]}" "${SCAN[@]}"
fi
