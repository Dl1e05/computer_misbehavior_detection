#!/usr/bin/env bash
# Докачать дневной архив HARE, сверить MD5, распаковать со сверкой SHA-256, обновить список роликов. Можно повторять.
#   training/fall/get_hare.sh <unz.py>
set -e
cd "$(dirname "$0")/../.."; D=data/raw/hare; F=$D/HARE_DAY.zip
if [ ! -f $F ]; then
  n=0; until curl -sSL --fail -C - --retry 10 --retry-delay 15 -o $F.part "https://zenodo.org/api/records/24432867/files/HARE_DAY.zip/content"; do
    n=$((n+1)); [ $n -ge 30 ] && { echo "FAIL загрузка"; exit 1; }; sleep 20; done
  got=$(md5sum $F.part | cut -d' ' -f1); grep -q "$got" $D/zenodo_record.json || { echo "FAIL MD5 $got"; exit 1; }
  mv $F.part $F; echo "архив цел: $got"
fi
.venv/Scripts/python -I "$1" "$(pwd -W)/$D" DAY
.venv/Scripts/python training/fall/videos_v5.py | grep -a "hare\|MEVA"
echo UNPACKED
