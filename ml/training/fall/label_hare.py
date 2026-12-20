"""FALL_V5: листы кадров для ручной разметки HARE (до прогона моделей).

    python training/fall/label_hare.py first --role test --out <папка>     # первый кадр и кадр через 25% ролика
    python training/fall/label_hare.py onset --ids id1,id2 --out <папка>   # 10 кадров равномерно по ролику с подписью времени

Решения пишем руками в data/annotations/fall_v5_hare.csv: video_id,use,start_s,note
(use=0 — в начале уже лежит, падения в ролике нет).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from data_v5 import ROOT, read


def grab(r, times, width):
    cap = cv2.VideoCapture(str(ROOT / r.file))
    want, out, i = {int(round(t * r.fps)): t for t in times}, {}, 0
    while want and i <= max(want):
        if not cap.grab():
            break
        if i in want:
            ok, im = cap.retrieve()
            out[want[i]] = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])))
        i += 1
    cap.release()
    return [out.get(t) for t in times]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["first", "onset"])
    p.add_argument("--role", default="test")
    p.add_argument("--tag", default="")
    p.add_argument("--ids", default="")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    rows = sorted((r for r in read() if r.source == "hare" and r.cls == "Fall" and r.role == a.role
                   and (not a.tag or a.tag in r.tags)), key=lambda r: r.video_id)
    if a.ids:
        ids = Path(a.ids).read_text().split() if Path(a.ids).exists() else a.ids.split(",")
        rows = [r for r in rows if r.video_id in ids]
    W, n = (230, 0) if a.mode == "first" else (190, 0)
    tiles, pages = [], []
    for k, r in enumerate(rows):
        ts = [0.0, 0.25 * r.duration_s] if a.mode == "first" else [round(x, 2) for x in np.arange(10) * max(0.2, (r.duration_s - 0.1) / 10)]
        ims = [im if im is not None else np.zeros((117 if W == 230 else 97, W, 3), np.uint8) for im in grab(r, ts, W)]
        h = min(i.shape[0] for i in ims)
        ims = [i[:h].copy() for i in ims]
        for t, im in zip(ts, ims):
            cv2.putText(im, f"#{k}" if t == 0 else f"{t:.1f}", (3, 14), 0, 0.5, (0, 0, 0), 3)
            cv2.putText(im, f"#{k}" if t == 0 else f"{t:.1f}", (3, 14), 0, 0.5, (0, 255, 255), 1)
        if a.mode == "onset":
            ims += [np.zeros_like(ims[0])] * (10 - len(ims))
        tiles.append(np.hstack(ims[:10]))
    per_row, rows_n = (4, 12) if a.mode == "first" else (1, 16)
    hh = min(t.shape[0] for t in tiles)
    tiles = [t[:hh] for t in tiles]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(tiles), per_row * rows_n):
        part = tiles[i:i + per_row * rows_n]
        part += [np.zeros_like(tiles[0])] * (-len(part) % per_row)
        cv2.imwrite(str(out / f"{a.mode}_{a.tag or 'all'}_{i:03d}.jpg"),
                    np.vstack([np.hstack(part[j:j + per_row]) for j in range(0, len(part), per_row)]))
    (out / f"{a.mode}_{a.tag or 'all'}.txt").write_text("\n".join(f"{k} {r.video_id} {r.duration_s}" for k, r in enumerate(rows)))
    print(len(rows), "роликов ->", out)


if __name__ == "__main__":
    main()
