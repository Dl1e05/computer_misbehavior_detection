"""Как выглядела сцена без людей несколько секунд назад — чтобы понять, что вещь на этом месте появилась только что.

Кадр копим там, где сейчас нет рамок людей: под человеком остаётся то, что было до него. Раз в секунду — снимок.
"""
from __future__ import annotations

from collections import deque
from datetime import datetime

import cv2
import numpy as np

WIDTH = 960                     # мельче не надо: дальний ноутбук и так 50–60 пикселей


class SceneMemory:
    def __init__(self, back_s: float, min_back_s: float = 3.0):
        self.back_s, self.min_back_s = back_s, min_back_s
        self.reset()

    def reset(self) -> None:
        self._img = self._ok = None
        self._shots: deque = deque()                    # (ts, картинка, где она настоящая)

    @staticmethod
    def view(image) -> tuple[np.ndarray, np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if image.shape[1] > WIDTH:
            k = WIDTH / image.shape[1]
            gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        return gray, np.ones(gray.shape, bool)

    def add(self, now: datetime, image, persons) -> None:
        if image is None:
            return
        gray, _ = self.view(image)
        k = gray.shape[1] / image.shape[1]
        if self._img is None or self._img.shape != gray.shape:
            self.reset()
            self._img, self._ok = gray.copy(), np.zeros(gray.shape, bool)
        free = np.ones(gray.shape, bool)
        for t in persons:
            x1, y1, x2, y2 = (int(v * k) for v in t.bbox)
            free[max(0, y1 - 2):max(0, y2 + 3), max(0, x1 - 2):max(0, x2 + 3)] = False
        self._img[free], self._ok[free] = gray[free], True
        if not self._shots or (now - self._shots[-1][0]).total_seconds() >= 1.0:
            self._shots.append((now, self._img.copy(), self._ok.copy()))
        while len(self._shots) > 1 and (now - self._shots[1][0]).total_seconds() >= self.back_s:
            self._shots.popleft()

    def before(self, now: datetime):
        """Самый старый снимок (не старше back_s с небольшим) или None, если смотрим недавно."""
        if not self._shots or (now - self._shots[0][0]).total_seconds() < self.min_back_s:
            return None
        return self._shots[0][1:]


def crop(shot, bbox, frame_w: int) -> np.ndarray | None:
    """Кусок снимка под рамкой в координатах кадра; None — там всё время кто-то стоял."""
    img, ok = shot
    k = img.shape[1] / frame_w
    x1, y1, x2, y2 = (int(round(max(0, v) * k)) for v in bbox)
    if x2 - x1 < 4 or y2 - y1 < 4 or not ok[y1:y2, x1:x2].all():
        return None
    return img[y1:y2, x1:x2]


def changed(was: np.ndarray, cur: np.ndarray, same: float, min_diff: float = 10.0) -> bool:
    """Другой рисунок И заметно другая яркость: на гладкой парте рисунок — один шум, он «другой» всегда."""
    a, b = (cv2.GaussianBlur(cv2.resize(x, (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32) for x in (was, cur))
    if float(np.abs(a - b).mean()) < min_diff:
        return False
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return d < 1e-6 or float((a * b).sum() / d) < same
