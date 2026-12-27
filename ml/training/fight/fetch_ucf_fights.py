"""Драка V9: из архива UCF-Crime качаем только драки (Fighting, Assault) и, по желанию, обычные ролики (FIGHT_V9.md).

Архив читается диапазонами байт (HttpFile из scripts/fetch_ucf_crime.py) — весь архив (~100 ГБ) не нужен.
UCF-Crime: W. Sultani, C. Chen, M. Shah, CVPR 2018; лицензии на странице нет — только исследование, видео и веса
не публикуем (как в R1).

    python training/fight/fetch_ucf_fights.py --list            # размеры папок архива
    python training/fight/fetch_ucf_fights.py                   # Fighting + Assault
    python training/fight/fetch_ucf_fights.py --normals test    # + Testing_Normal_Videos_Anomaly (150)
    python training/fight/fetch_ucf_fights.py --only Fighting --reverse   # второй процесс навстречу

Выход: data/raw/ucf_crime/UCF_Crimes/... (та же раскладка, что у scripts/fetch_ucf_crime.py). Готовые файлы
пропускаются — прерванную загрузку продолжает та же команда.
"""
from __future__ import annotations

import argparse
import io
import os
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ML = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ML / "scripts"))

from fetch_ucf_crime import URL, HttpFile  # noqa: E402

OUT = ML / "data" / "raw" / "ucf_crime"
FIGHT_CLASSES = ("Fighting", "Assault")
NORMALS = {"test": "/Testing_Normal_Videos_Anomaly/"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--normals", choices=sorted(NORMALS), help="ещё и обычные ролики")
    ap.add_argument("--only", help="только эта папка (Fighting / Assault / Testing_Normal_Videos_Anomaly)")
    ap.add_argument("--reverse", action="store_true", help="с конца списка (второй процесс навстречу)")
    args = ap.parse_args()
    zf = zipfile.ZipFile(io.BufferedReader(HttpFile(URL), buffer_size=1 << 20))
    infos = [i for i in zf.infolist() if not i.is_dir()]
    if args.list:
        by = defaultdict(lambda: [0, 0])
        for i in infos:
            k = "/".join(i.filename.split("/")[:-1])
            by[k][0] += 1
            by[k][1] += i.file_size
        for k in sorted(by):
            print(f"{by[k][0]:5d}  {by[k][1] / 1e9:7.2f} ГБ  {k}")
        return
    keys = [f"/{c}/" for c in FIGHT_CLASSES] + ([NORMALS[args.normals]] if args.normals else [])
    if args.only:
        keys = [f"/{args.only}/"]
    sel = [i for i in infos if any(k in i.filename for k in keys)]
    if args.reverse:
        sel = sel[::-1]
    total, done = sum(i.file_size for i in sel), 0
    print(f"файлов {len(sel)}, {total / 1e9:.2f} ГБ", flush=True)
    for n, i in enumerate(sel, 1):
        dst = OUT / i.filename
        if dst.exists() and dst.stat().st_size == i.file_size:
            done += i.file_size
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f"{dst.suffix}.{os.getpid()}.part")
        with zf.open(i) as src, tmp.open("wb") as f:
            while chunk := src.read(8 << 20):
                f.write(chunk)
        if dst.exists() and dst.stat().st_size == i.file_size:       # второй процесс успел раньше
            tmp.unlink(missing_ok=True)
        else:
            tmp.replace(dst)
        done += i.file_size
        print(f"{n}/{len(sel)}  {done / 1e9:.2f}/{total / 1e9:.2f} ГБ  {i.filename}", flush=True)
    print("готово")


if __name__ == "__main__":
    main()
