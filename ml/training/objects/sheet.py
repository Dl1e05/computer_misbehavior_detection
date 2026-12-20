"""Лист кадров с рамками для проверки глазами: python training/objects/sheet.py --split dev --out лист.jpg"""
import argparse
import random
from collections import defaultdict
from csv import DictReader
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parents[2] / "data/processed/objects"

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="train")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--crop", type=int, default=0, help="показать окрестность рамки, px")
a = ap.parse_args()
by = defaultdict(list)
files = sorted((BASE / "meva" / a.split).glob("*.jpg"))
if (BASE / "meva_frames.csv").exists():
    for r in DictReader((BASE / "meva_frames.csv").open(encoding="utf-8")):
        by[Path(r["image"]).name].append(r)
else:
    for r in DictReader((BASE / "meva_boxes.csv").open(encoding="utf-8")):
        by[f"{r['clip']}_{r['frame']}.jpg"].append(r)
random.Random(1).shuffle(files)
cells = []
for f in files[:a.n]:
    im = cv2.imread(str(f))
    for r in by[f.name]:
        x1, y1, x2, y2 = (int(r[k]) for k in ("x1", "y1", "x2", "y2"))
        cv2.rectangle(im, (x1, y1), (x2, y2), (0, 0, 255), 3)
    if a.crop:
        r = by[f.name][0]
        cx, cy = (int(r["x1"]) + int(r["x2"])) // 2, (int(r["y1"]) + int(r["y2"])) // 2
        x0, y0 = max(0, cx - a.crop), max(0, cy - a.crop)
        im = im[y0:y0 + 2 * a.crop, x0:x0 + 2 * a.crop]
    im = cv2.resize(im, (640, 360 if not a.crop else 640))
    cv2.putText(im, f.name[11:40], (5, 20), 0, 0.6, (0, 255, 255), 2)
    cells.append(im)
cells += [np.zeros_like(cells[0])] * (-len(cells) % 3)
cv2.imwrite(a.out, np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]))
