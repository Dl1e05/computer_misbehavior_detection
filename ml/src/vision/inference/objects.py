"""Отдельный детектор предметов: сумка, ноутбук, телефон, монитор, клавиатура с высоких камер (OBJECTS_V1.md).

Людей по-прежнему ищет yolo26n (detector.py). Предметы мелкие и стоят подолгу, поэтому им нужен больший вход (960 и выше),
зато хватает run_hz прогонов в секунду — только на камерах, где правилам нужны objects.
Вес без COCO-имён: класс «bag» — рюкзак, сумка и чемодан вместе (с высоты детектор путает их от кадра к кадру,
и трек рвётся). Веса COCO тоже годятся: их классы сводятся к нашим (OURS).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from vision.inference.detector import boxes_to_array

NAMES = {0: "bag", 1: "laptop", 2: "phone", 3: "monitor", 4: "keyboard"}
OURS = {"backpack": 0, "handbag": 0, "suitcase": 0, "bag": 0, "laptop": 1, "cell phone": 2, "phone": 2,
        "tv": 3, "monitor": 3, "keyboard": 4}


def class_map(model_names: dict[int, str]) -> dict[int, int]:
    """Классы весов -> наши; остальные (люди, стулья) не берём."""
    return {i: OURS[n] for i, n in model_names.items() if n in OURS}


def merge_same_place(boxes: np.ndarray, iou_thr: float = 0.6) -> np.ndarray:
    """Одна вещь двумя рамками (рюкзак и сумка сразу) -> самая уверенная."""
    boxes = boxes[np.argsort(-boxes[:, 4])] if len(boxes) else boxes
    keep: list[np.ndarray] = []
    for b in boxes:
        for k in keep:
            if k[5] != b[5]:
                continue
            w, h = min(k[2], b[2]) - max(k[0], b[0]), min(k[3], b[3]) - max(k[1], b[1])
            if w > 0 and h > 0:
                inter = w * h
                if inter / ((k[2] - k[0]) * (k[3] - k[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter) >= iou_thr:
                    break
        else:
            keep.append(b)
    return np.array(keep, dtype=np.float32).reshape(-1, 6)


class ObjectDetector:
    """available=False, если весов нет: правила предметов тогда выключаются, узел работает (как у огня)."""

    names = NAMES

    def __init__(self, weights: str, imgsz: int = 960, conf: float = 0.1, device: int | str = 0, half: bool = True):
        self.reason: str | None = None
        self.available = Path(weights).is_file()
        if not self.available:
            self.reason = f"нет весов {weights}"
            return
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.map = class_map(self.model.names)
        self.kw = dict(imgsz=imgsz, conf=conf, device=device, quantize=16 if half and device != "cpu" else None,
                       classes=sorted(self.map), verbose=False)

    @classmethod
    def from_config(cls, cfg: dict) -> "ObjectDetector":
        return cls(**cfg)

    def warmup(self, batch: int = 1) -> None:
        self([np.zeros((480, 640, 3), dtype=np.uint8)] * batch)

    def __call__(self, images: Sequence[np.ndarray]) -> list[np.ndarray]:
        if not images or not self.available:
            return [np.empty((0, 6), dtype=np.float32) for _ in images]
        out = []
        for r in self.model.predict(list(images), **self.kw):
            b = boxes_to_array(r.boxes)
            b[:, 5] = [self.map[int(c)] for c in b[:, 5]]
            out.append(merge_same_place(b))
        return out
