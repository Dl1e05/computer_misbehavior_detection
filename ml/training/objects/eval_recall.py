"""Сколько размеченных сумок находит детектор на высоких камерах MEVA (recall; precision тут не посчитать).

    python training/objects/eval_recall.py --weights weights/yolo26n.pt,weights/yolo26s.pt --modes 640,960,1280,tiles

Сумка найдена: рамка класса «сумка» (рюкзак / сумка / чемодан) с IoU >= 0.3. Вещь засчитана, если найдена хотя бы на
половине своих кадров. «Рамок на кадр» — сколько всего рамок сумок даёт модель (растёт вместе с ложными).
visible_* — то же без вещей, закрытых человеком или скамейкой (visible.py, ответы в data/annotations).
tiles — 2×2 куска с перекрытием 20% при imgsz 960 плюс весь кадр. Test — только с --split test, один раз в конце.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from gpu import gpu  # noqa: E402
from visible import answers, hidden  # noqa: E402

OUT = ROOT / "data/processed/objects"
BAG = {"backpack", "handbag", "suitcase", "bag"}


def iou(a, b) -> np.ndarray:
    """a (n,4), b (m,4) -> (n,m)"""
    x1, y1 = np.maximum(a[:, None, 0], b[None, :, 0]), np.maximum(a[:, None, 1], b[None, :, 1])
    x2, y2 = np.minimum(a[:, None, 2], b[None, :, 2]), np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = lambda r: (r[:, 2] - r[:, 0]) * (r[:, 3] - r[:, 1])  # noqa: E731
    return inter / np.clip(area(a)[:, None] + area(b)[None] - inter, 1e-6, None)


def nms(boxes: np.ndarray, thr: float = 0.5) -> np.ndarray:
    boxes, keep = boxes[np.argsort(-boxes[:, 4])], []
    while len(boxes):
        keep.append(boxes[0])
        boxes = boxes[1:][iou(boxes[:1, :4], boxes[1:, :4])[0] < thr]
    return np.array(keep).reshape(-1, 6)


def tiles(w: int, h: int, frac: float = 0.6) -> list[tuple[int, int, int, int]]:
    tw, th = int(w * frac), int(h * frac)
    return [(0, 0, w, h)] + [(x, y, x + tw, y + th) for y in (0, h - th) for x in (0, w - tw)]


def predict(model, im: np.ndarray, mode: str, classes: list[int], conf: float = 0.05) -> np.ndarray:
    """mode: 960 / tiles / 1280f (плюс зеркальная копия) / 960+1280 (сумма режимов)"""
    if "+" in mode:
        return nms(np.concatenate([predict(model, im, m, classes, conf) for m in mode.split("+")]))
    if mode.endswith("f"):
        b = predict(model, im[:, ::-1].copy(), mode[:-1], classes, conf)
        b[:, [0, 2]] = im.shape[1] - b[:, [2, 0]]
        return nms(np.concatenate([predict(model, im, mode[:-1], classes, conf), b]))
    size = 960 if mode == "tiles" else int(mode)
    parts = tiles(im.shape[1], im.shape[0]) if mode == "tiles" else [(0, 0, im.shape[1], im.shape[0])]
    res = model.predict([im[y1:y2, x1:x2] for x1, y1, x2, y2 in parts], imgsz=size, conf=conf, classes=classes,
                        quantize=16, device=0, verbose=False)
    out = []
    for r, (x, y, *_ ) in zip(res, parts):
        b = np.hstack([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None], r.boxes.cls.cpu().numpy()[:, None]])
        b[:, [0, 2]] += x
        b[:, [1, 3]] += y
        out.append(b)
    return nms(np.concatenate(out)) if out else np.zeros((0, 6))


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="weights/yolo26n.pt")
    ap.add_argument("--modes", default="640,960,1280,tiles")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--tag", default="base")
    args = ap.parse_args()
    rows = [r for r in csv.DictReader((OUT / "meva_frames.csv").open(encoding="utf-8")) if r["split"] == args.split]
    closed = hidden(args.split) if answers(args.split).exists() else set()
    by = defaultdict(list)
    for r in rows:
        by[r["image"]].append(r)
    from ultralytics import YOLO
    rep = []
    with gpu(f"замер recall сумок, {args.split}", "10 мин"):
        for w in args.weights.split(","):
            model = YOLO(str(ROOT / w))
            classes = [i for i, n in model.names.items() if n in BAG]
            for mode in args.modes.split(","):
                hit, per_frame, ms = defaultdict(list), [], []
                for image, gts in by.items():
                    im = cv2.imread(str(OUT / "meva" / image))
                    t = cv2.getTickCount()
                    p = predict(model, im, mode, classes)
                    ms.append((cv2.getTickCount() - t) / cv2.getTickFrequency() * 1000)
                    per_frame.append((p[:, 4] >= 0.25).sum())
                    g = np.array([[float(x[k]) for k in ("x1", "y1", "x2", "y2")] for x in gts])
                    ov = iou(g, p[:, :4]) >= 0.3
                    for j, x in enumerate(gts):
                        size = max(g[j, 2] - g[j, 0], g[j, 3] - g[j, 1])
                        hit[image.rsplit("_", 1)[0], x["obj"]].append((p[ov[j], 4].max() if ov[j].any() else 0.0, size, (image, x["obj"]) in closed))
                allh = [c for v in hit.values() for c, *_ in v]
                line = {"weights": w, "mode": mode, "boxes": len(allh), "items": len(hit), "ms": round(float(np.median(ms)), 1),
                        "per_frame": round(float(np.mean(per_frame)), 2)}
                seen = {k: [x for x in v if not x[2]] for k, v in hit.items() if not all(x[2] for x in v)}
                if closed:
                    line["visible_items"] = len(seen)
                for c in (0.10, 0.15, 0.20, 0.25):
                    if closed:
                        line[f"visible_recall@{c}"] = round(float(np.mean([np.mean([x[0] >= c for x in v]) >= 0.5 for v in seen.values()])), 3)
                    line[f"recall_boxes@{c}"] = round(float(np.mean(np.array(allh) >= c)), 3)
                    line[f"recall_items@{c}"] = round(float(np.mean([np.mean([x[0] >= c for x in v]) >= 0.5 for v in hit.values()])), 3)
                for lo, hi in ((0, 40), (40, 80), (80, 9999)):
                    s = [c >= 0.25 for v in hit.values() for c, z, _ in v if lo <= z < hi]
                    line[f"{lo}-{hi}px"] = f"{np.mean(s):.2f} ({len(s)})" if s else "-"
                rep.append(line)
                print(json.dumps(line, ensure_ascii=False), flush=True)
    path = ROOT / f"reports/eval/objects_recall_{args.split}_{args.tag}.json"
    path.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
