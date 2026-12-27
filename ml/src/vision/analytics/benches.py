"""Скамейки камеры: где лежать можно (для правила «лежит на полу», rules/floor.py; отчёт FALL_FLOOR.md).

Камера неподвижна, поэтому скамейки ищем заранее и редко: при запуске раз в warm_s, потом раз в recheck_s.
Скамейка — рамка, которую видно много раз на одном месте; одиночная ошибка детектора ею не станет.
Место закрыли люди — эта проба не говорит, что скамейку убрали. Что-то изменилось — снова смотрим часто.
Модель и память отделены: в тестах вместо BenchFinder любая функция image -> рамки.
"""
from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vision.inference.pose import iou

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]


class BenchFinder:
    """Готовая модель COCO, классы bench и couch. Одна на процесс, грузится при первом поиске."""

    _models: dict = {}

    def __init__(self, weights: str = "weights/yolo26s.pt", imgsz: int = 1280, conf: float = 0.3, device: int | str = 0):
        self.weights, self.imgsz, self.conf, self.device = weights, imgsz, conf, device

    def __call__(self, image: np.ndarray) -> list[tuple]:
        key = (self.weights, str(self.device))
        if key not in self._models:
            from ultralytics import YOLO
            path = Path(self.weights)
            self._models[key] = YOLO(str(path if path.is_absolute() else ROOT / path))
        m = self._models[key]
        cls = [i for i, n in m.names.items() if n in ("bench", "couch")]
        r = m.predict(image, imgsz=self.imgsz, conf=self.conf, classes=cls, device=self.device, verbose=False)[0]
        return [tuple(map(float, b)) for b in r.boxes.xyxy.cpu().numpy()]


def covered(box, by) -> float:
    """Какая доля box лежит внутри by."""
    w, h = min(box[2], by[2]) - max(box[0], by[0]), min(box[3], by[3]) - max(box[1], by[1])
    return max(w, 0.0) * max(h, 0.0) / max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)


@dataclass
class _Place:
    boxes: deque
    seen: deque = field(default_factory=deque)      # 1 — видна, 0 — не видна (пробы, где место открыто)
    bench: bool = False

    @property
    def box(self) -> tuple:
        return tuple(np.median(np.asarray(self.boxes), axis=0))


class BenchMemory:
    def __init__(self, finder=None, warm_s: float = 20.0, warm_n: int = 10, recheck_s: float = 900.0,
                 min_seen: int = 4, keep_n: int = 12, same: float = 0.5):
        self.finder = finder
        self.warm_s, self.warm_n, self.recheck_s = warm_s, warm_n, recheck_s
        self.min_seen, self.keep_n, self.same = min_seen, keep_n, same
        self.places: list[_Place] = []
        self.next_t, self.fast = -1e9, warm_n        # когда следующая проба и сколько ещё частых

    def benches(self) -> list[tuple]:
        return [p.box for p in self.places if p.bench]

    def look(self, now: float, image, people) -> None:
        """Зовём на каждом кадре; работает только когда подошло время пробы."""
        if self.finder is None or image is None or now < self.next_t:
            return
        try:
            boxes = self.finder(image)
        except Exception:                            # без скамеек правило работает: тревога придёт и на скамейке
            log.exception("поиск скамеек не сработал, следующая попытка через %.0f с", self.recheck_s)
            self.next_t = now + self.recheck_s
            return
        if self._add(boxes, people):
            self.fast = max(self.fast, self.warm_n)
        self.fast = max(0, self.fast - 1)
        self.next_t = now + (self.warm_s if self.fast else self.recheck_s)

    def restart(self) -> None:
        """Камера переподключилась: время пошло заново, выученные места остаются и перепроверяются."""
        self.next_t, self.fast = -1e9, self.warm_n

    def _add(self, boxes, people) -> bool:
        """Учесть пробу -> изменилось ли что-то (новое место или известная скамейка пропала)."""
        changed, left = False, list(boxes)
        for p in self.places:
            b = max(left, key=lambda x: iou(x, p.box), default=None)
            if b is not None and iou(b, p.box) >= self.same:
                left.remove(b)
                p.boxes.append(b)
                p.seen.append(1)
            elif not any(covered(p.box, q) >= 0.2 for q in people):
                p.seen.append(0)
                changed |= p.bench
        for b in left:
            self.places.append(_Place(deque([b], maxlen=self.keep_n), deque([1], maxlen=self.keep_n)))
            changed = True
        for p in self.places:
            n = sum(p.seen)
            p.bench = n >= self.min_seen and n >= (0.25 if p.bench else 0.5) * len(p.seen)
        self.places = [p for p in self.places if p.bench or sum(p.seen) >= 0.25 * len(p.seen)]
        return changed
