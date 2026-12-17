"""«Вещь видна»: находит ли детектор украденную вещь на кадрах до кражи (THEFT_YT.md, только dev).

    python training/theft/eval_items.py --weights yolo26n,yolo26s,yolo26m --imgsz 640,1280

Рамки — data/annotations/yt_items.csv (visibility=yes). Вещь на кадре найдена, если есть рамка с IoU >= 0.3 и
conf >= порога; вещь «видна», если найдена хотя бы на половине кадров (2 кадра/с).
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import vision.rules  # noqa: E402,F401  (сначала правила: иначе круговой импорт)
from vision.analytics.objects import _iou  # noqa: E402
from vision.inference.detector import BatchDetector  # noqa: E402

ANN = ROOT / "data" / "annotations"
CLS = {24: "backpack", 26: "handbag", 28: "suitcase", 63: "laptop", 67: "cell phone"}
SAME = {"laptop": {63}, "phone": {67}, "bag": {24, 26, 28}, "backpack": {24, 26, 28}, "wallet": set()}


def read(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolo26n,yolo26s,yolo26m")
    ap.add_argument("--imgsz", default="640,1280")
    args = ap.parse_args()
    segs = {r["video_id"]: r for r in read(ANN / "yt_segments.csv")}
    items = [i for i in read(ANN / "yt_items.csv") if i["visibility"] == "yes"]
    bad = [i["video_id"] for i in items if segs[i["video_id"]]["split"] != "dev"]
    if bad:
        sys.exit(f"не dev: {bad}")                                # test трогаем один раз в конце
    frames = []
    for it in items:
        s = segs[it["video_id"]]
        cap, t0, fs = cv2.VideoCapture(str(ROOT / "data/raw/youtube" / f"{s['clip_id']}.mp4")), float(s["cam_start_s"]), []
        for t in np.arange(float(it["from_s"]) + 0.5, float(it["to_s"]), 0.5):
            cap.set(cv2.CAP_PROP_POS_MSEC, (t - t0) * 1000)
            ok, f = cap.read()
            if ok:
                fs.append(f)
        frames.append(fs)
    print("модель | imgsz | вещь | кадров | доля найденных при conf 0.10 / 0.25 / 0.30 (тот же класс) | любой класс вещи 0.25 | медиана conf")
    for w in args.weights.split(","):
        for size in map(int, args.imgsz.split(",")):
            det = BatchDetector(str(ROOT / "weights" / f"{w}.pt"), imgsz=size, conf=0.05)
            for it, fs in zip(items, frames):
                h, wd = fs[0].shape[:2]
                gt = [float(it[k]) * s for k, s in zip(("x1", "y1", "x2", "y2"), (wd, h, wd, h))]
                own, anyc = [], []
                for k in range(0, len(fs), 8):
                    for d in det(fs[k:k + 8], classes=tuple(CLS)):
                        hit = [(float(r[4]), int(r[5])) for r in d if _iou(r[:4], gt) >= 0.3]
                        own.append(max((c for c, k_ in hit if k_ in SAME[it["object_class"]]), default=0.0))
                        anyc.append(max((c for c, _ in hit), default=0.0))
                own, anyc = np.array(own), np.array(anyc)
                print(f"{w} | {size} | {it['video_id']}#{it['item']} {it['object_class']} | {len(own)} | "
                      f"{(own >= .1).mean():.2f} / {(own >= .25).mean():.2f} / {(own >= .3).mean():.2f} | "
                      f"{(anyc >= .25).mean():.2f} | {np.median(own):.2f}", flush=True)


if __name__ == "__main__":
    main()
