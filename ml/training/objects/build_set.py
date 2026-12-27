"""Обучающая выборка детектора предметов: MEVA train (высокие камеры) + COCO с теми же вещами.

    python training/objects/build_set.py --coco 12000 --name v1

В MEVA размечены не все сумки кадра, остальное доразмечает учитель yolo26x (кадр + нарезка 2×2):
  conf >= 0.45 -> метка; 0.15–0.45 -> место замазываем (не знаем, вещь ли это); настоящая разметка всегда главнее.
Кадр 1920×1080 режем ещё и на 4 куска: мелкие вещи учатся в том размере, в каком их увидит нарезка.
val обучения — COCO val + 10% роликов MEVA train (по роликам). dev и test MEVA сюда не попадают — проверяется.
Выход: data/processed/objects/<name>/{images,labels} (MEVA) и <name>.yaml.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from eval_recall import OUT, iou, predict, tiles  # noqa: E402
from fetch_coco import NAMES  # noqa: E402
from gpu import gpu  # noqa: E402

COCO2OURS = {24: 0, 26: 0, 28: 0, 63: 1, 67: 2, 62: 3, 66: 4}
SURE, MAYBE = 0.45, 0.15


def merge(gt: np.ndarray, teacher: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """-> (метки [cls, x1, y1, x2, y2], места «не знаем»)."""
    labels, unsure = [[0, *b] for b in gt], []
    for b in teacher[np.argsort(-teacher[:, 4])] if len(teacher) else []:
        have = np.array([x[1:] for x in labels]).reshape(-1, 4)
        if len(have) and iou(b[None, :4], have).max() >= 0.4:
            continue
        (labels if b[4] >= SURE else unsure).append([COCO2OURS[int(b[5])], *b[:4]] if b[4] >= SURE else list(b[:4]))
    return np.array(labels, float).reshape(-1, 5), np.array(unsure, float).reshape(-1, 4)


def hide(im: np.ndarray, unsure: np.ndarray, labels: np.ndarray) -> np.ndarray:
    im = im.copy()
    for x1, y1, x2, y2 in unsure.round().astype(int):
        if len(labels) and iou(np.array([[x1, y1, x2, y2]], float), labels[:, 1:]).max() > 0.05:
            continue                                           # рядом настоящая вещь — не портим её
        x1, y1 = max(x1, 0), max(y1, 0)
        if x2 - x1 > 1 and y2 - y1 > 1:
            im[y1:y2, x1:x2] = im[y1:y2, x1:x2].mean((0, 1))
    return im


def cut(im: np.ndarray, labels: np.ndarray, box) -> tuple[np.ndarray, list[str]]:
    x0, y0, x1, y1 = box
    w, h, out = x1 - x0, y1 - y0, []
    for c, *b in labels:
        cx = np.clip([b[0] - x0, b[2] - x0], 0, w)
        cy = np.clip([b[1] - y0, b[3] - y0], 0, h)
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1)
        if (cx[1] - cx[0]) * (cy[1] - cy[0]) / area < 0.5:
            continue
        out.append(f"{int(c)} {cx.mean() / w:.6f} {cy.mean() / h:.6f} {(cx[1] - cx[0]) / w:.6f} {(cy[1] - cy[0]) / h:.6f}")
    return im[y0:y1, x0:x1], out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", type=int, default=12000)
    ap.add_argument("--repeat", type=int, default=3, help="сколько раз за эпоху показывать MEVA")
    ap.add_argument("--name", default="v1")
    args = ap.parse_args()
    by = defaultdict(list)
    for r in csv.DictReader((OUT / "meva_frames.csv").open(encoding="utf-8")):
        if r["split"] == "train":
            assert r["camera"] not in ("G331", "G421", "G423")
            by[r["image"]].append([float(r[k]) for k in ("x1", "y1", "x2", "y2")])
    base, n, lists = OUT / args.name, Counter(), defaultdict(list)
    for s in ("images", "labels"):
        (base / s).mkdir(parents=True, exist_ok=True)
    from ultralytics import YOLO
    with gpu("доразметка MEVA учителем yolo26x", "10 мин"):
        teacher = YOLO(str(ROOT / "weights/yolo26x.pt"))
        for image, gt in by.items():
            im = cv2.imread(str(OUT / "meva" / image))
            labels, unsure = merge(np.array(gt), predict(teacher, im, "tiles", list(COCO2OURS), MAYBE))
            n["разметка MEVA"] += len(gt)
            n.update(f"учитель {NAMES[int(c)]}" for c in labels[len(gt):, 0])
            n["замазано"] += len(unsure)
            im = hide(im, unsure, labels)
            clip = Path(image).stem.rsplit("_", 1)[0]
            part = "val" if zlib.crc32(clip.encode()) % 10 == 0 else "train"
            for k, box in enumerate(tiles(im.shape[1], im.shape[0])):
                piece, lab = cut(im, labels, box)
                if k and not lab and random.Random(image + str(k)).random() > 0.3:
                    continue                                   # пустых кусков достаточно трети
                name = f"{Path(image).stem}_{k}"
                cv2.imwrite(str(base / "images" / f"{name}.jpg"), piece, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (base / "labels" / f"{name}.txt").write_text("\n".join(lab), encoding="utf-8")
                lists[part].append(str(base / "images" / f"{name}.jpg"))
    coco = sorted((OUT / "coco/images/train").glob("*.jpg"))
    coco = random.Random(0).sample(coco, min(args.coco, len(coco)))
    n["кусков MEVA train"], n["кусков MEVA val"] = len(lists["train"]), len(lists["val"])
    train = [str(p) for p in coco] + lists["train"] * args.repeat
    val = [str(p) for p in sorted((OUT / "coco/images/val").glob("*.jpg"))] + lists["val"]
    (OUT / f"{args.name}_train.txt").write_text("\n".join(train), encoding="utf-8")
    (OUT / f"{args.name}_val.txt").write_text("\n".join(val), encoding="utf-8")
    (OUT / f"{args.name}.yaml").write_text(yaml.safe_dump({
        "path": str(OUT), "train": f"{args.name}_train.txt", "val": f"{args.name}_val.txt",
        "names": dict(enumerate(NAMES))}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(dict(n), f"\ntrain {len(train)} (COCO {len(coco)}), val {len(val)} -> {OUT / args.name}.yaml")


if __name__ == "__main__":
    main()
