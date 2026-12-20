"""Видна ли размеченная сумка MEVA на кадре: разметка MEVA держит рамку и тогда, когда вещь закрыл человек или скамейка.

    python training/objects/visible.py --split dev --out папка     # все рамки подряд, без ответов моделей

Ответы: data/annotations/objects_visible_<split>.csv (id, image, obj, visible): 1 — видна примерно половина вещи или больше,
0 — закрыта, рамка пустая или в ней не сумка. Нумерация — порядок meva_frames.csv, перемешанный с seed 0.
Для test лист смотрим ДО запуска любой модели.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/processed/objects"
CELL, COLS, ROWS = 300, 6, 4


def answers(split: str) -> Path:
    return ROOT / f"data/annotations/objects_visible_{split}.csv"


def boxes(split: str) -> list[dict]:
    with (OUT / "meva_frames.csv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] == split]
    random.Random(0).shuffle(rows)
    return rows


def hidden(split: str) -> set[tuple[str, str]]:
    with answers(split).open(encoding="utf-8") as fh:
        return {(r["image"], r["obj"]) for r in csv.DictReader(fh) if r["visible"] == "0"}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", type=Path, default=OUT / "visible")
    ap.add_argument("--zeros", help="номера закрытых через запятую -> записать ответы")
    args = ap.parse_args()
    rows = boxes(args.split)
    if args.zeros is not None:
        zero = {int(x) for x in args.zeros.split(",") if x}
        with answers(args.split).open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["id", "image", "obj", "visible"])
            w.writerows([i, r["image"], r["obj"], int(i not in zero)] for i, r in enumerate(rows))
        print(f"{args.split}: рамок {len(rows)}, закрыто {len(zero)}")
        return
    args.out.mkdir(parents=True, exist_ok=True)
    per, pad = COLS * ROWS, 900
    for k in range(0, len(rows), per):
        cells = []
        for i, r in enumerate(rows[k:k + per], k):
            im = cv2.copyMakeBorder(cv2.imread(str(OUT / "meva" / r["image"])), pad, pad, pad, pad, cv2.BORDER_CONSTANT)
            x1, y1, x2, y2 = (float(r[c]) + pad for c in ("x1", "y1", "x2", "y2"))
            half = max(x2 - x1, y2 - y1) * 1.1 + 30
            a, b = int((x1 + x2) / 2 - half), int((y1 + y2) / 2 - half)
            c = cv2.resize(im[b:b + int(2 * half), a:a + int(2 * half)], (CELL, CELL))
            z = CELL / (2 * half)
            cv2.rectangle(c, (int((x1 - a) * z), int((y1 - b) * z)), (int((x2 - a) * z), int((y2 - b) * z)), (0, 0, 255), 1)
            cv2.putText(c, str(i), (3, 18), 0, 0.6, (0, 255, 255), 2)
            cells.append(c)
        cells += [np.zeros((CELL, CELL, 3), np.uint8)] * (per - len(cells))
        cv2.imwrite(str(args.out / f"{args.split}_{k // per}.jpg"),
                    np.vstack([np.hstack(cells[j:j + COLS]) for j in range(0, per, COLS)]))
    print(f"{args.split}: рамок {len(rows)}, листы в {args.out}")


if __name__ == "__main__":
    main()
