"""FALL_V5, шаг 1: видит ли детектор ЛЕЖАЩЕГО после падения — сравнение моделей, размеров и поворота кадра.

Только dev (Le2i Coffee_room/Home): есть рамки авторов, поэтому «увидел» = рамка модели совпала с рамкой автора
(IoU >= 0.3), а рамка в другом месте — лишняя. Кадры — раз в 0.5 с внутри сегментов fallen (OmniFall).

    python training/fall/det_study.py            # таблица + reports/eval/fall_v5_det_study.json

rot90: кадр поворачивается на 90° влево и вправо (лежащий выглядит стоящим), рамки возвращаются обратно.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from vision.eval.datasets import _omnifall_segments  # noqa: E402
from vision.inference.pose import iou  # noqa: E402

SCENES = ("Coffee_room_01", "Coffee_room_02", "Home_01", "Home_02")
VARIANTS = [("yolo26n", 640, False), ("yolo26n", 960, False), ("yolo26s", 640, False), ("yolo26m", 640, False),
            ("yolo26n-pose", 640, False), ("yolo26n", 640, True), ("yolo26s", 640, True), ("yolo26m", 640, True),
            ("yolo26n-pose", 640, True)]


def gt_boxes(f: Path) -> dict[int, tuple]:
    out = {}
    for ln in f.read_text(errors="ignore").splitlines():
        p = ln.replace(" ", "").split(",")
        if len(p) == 6:
            v = [int(float(x)) for x in p]
            if v[4] > v[2] and v[5] > v[3]:
                out[v[0]] = tuple(v[2:])
    return out


def frames():
    segs = _omnifall_segments(ROOT, "le2i")
    out = []
    for key, ss in sorted(segs.items()):
        scene, video = key.split("/")
        ann = ROOT / "data/raw/le2i" / scene / "ann" / f"{video}.txt"
        if scene not in SCENES or not ann.exists():
            continue
        gt = gt_boxes(ann)
        want = [t for s, e, c in ss if c == 2 for t in np.arange(s + 0.2, e, 0.5)]
        cap = cv2.VideoCapture(str(ROOT / "data/raw/le2i" / scene / f"{video}.avi"))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        need = {int(round(t * fps)) for t in want}
        i = 0
        while need and i <= max(need):
            ok, im = cap.read()
            if not ok:
                break
            if i in need and (i + 1) in gt:
                out.append((key, im, gt[i + 1]))
            i += 1
        cap.release()
    return out


def predict(model, ims, imgsz, rot):
    """-> на кадр: [(x1, y1, x2, y2, conf)] в координатах исходного кадра."""
    res = [[] for _ in ims]
    passes = [(None, ims)]
    if rot:
        passes += [(cv2.ROTATE_90_CLOCKWISE, [cv2.rotate(x, cv2.ROTATE_90_CLOCKWISE) for x in ims]),
                   (cv2.ROTATE_90_COUNTERCLOCKWISE, [cv2.rotate(x, cv2.ROTATE_90_COUNTERCLOCKWISE) for x in ims])]
    for r, xs in passes:
        for k in range(0, len(xs), 32):
            for j, o in enumerate(model.predict(xs[k:k + 32], imgsz=imgsz, conf=0.1, classes=[0], device=0,
                                                half=True, verbose=False)):
                h, w = ims[k + j].shape[:2]
                for (x1, y1, x2, y2), c in zip(o.boxes.xyxy.cpu().numpy(), o.boxes.conf.cpu().numpy()):
                    if r == cv2.ROTATE_90_CLOCKWISE:
                        x1, y1, x2, y2 = y1, h - x2, y2, h - x1
                    elif r == cv2.ROTATE_90_COUNTERCLOCKWISE:
                        x1, y1, x2, y2 = w - y2, x1, w - y1, x2
                    res[k + j].append((float(x1), float(y1), float(x2), float(y2), float(c)))
    return res


def main() -> None:
    from ultralytics import YOLO
    data = frames()
    vids = [d[0] for d in data]
    print(f"кадров с лежащим и рамкой автора: {len(data)} из {len(set(vids))} роликов", flush=True)
    ims, rows = [d[1] for d in data], []
    for name, imgsz, rot in VARIANTS:
        res = predict(YOLO(str(ROOT / "weights" / f"{name}.pt")), ims, imgsz, rot)
        best = np.array([max([b[4] for b in r if iou(b[:4], d[2]) >= 0.3], default=0.0) for r, d in zip(res, data)])
        extra = np.array([max([b[4] for b in r if iou(b[:4], d[2]) < 0.1], default=0.0) for r, d in zip(res, data)])
        lost = [v for v in sorted(set(vids)) if best[[i for i, x in enumerate(vids) if x == v]].max() < 0.25]
        row = {"model": name, "imgsz": imgsz, "rot90": rot, "videos_never_seen_025": len(lost),
               **{f"seen@{t}": round(float((best >= t).mean()), 3) for t in (0.1, 0.25, 0.5)},
               **{f"extra@{t}": round(float((extra >= t).mean()), 3) for t in (0.1, 0.25, 0.5)}}
        rows.append(row)
        print(row, flush=True)
    (ROOT / "reports/eval/fall_v5_det_study.json").write_text(json.dumps(
        {"frames": len(data), "videos": len(set(vids)), "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
