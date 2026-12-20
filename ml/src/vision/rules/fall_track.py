"""Падение: не терять лежащего (FALL_V5.md, шаг 1 — главная причина пропусков).

Детектор плохо узнаёт лежащих: трек обрывается в момент падения, и «лежит и не встал» проверить нечем.
TrackRepair продолжает оборвавшийся трек:

  трек пропал (а не ушёл давно) -> раз в find_dt с вырезаем место вокруг последней рамки и ищем человека
  pose-моделью в трёх поворотах (0, +90°, −90°): лежащий после поворота выглядит стоящим;
  нашли -> трек продолжается с тем же id (рамка + скелет); не нашли give_up_s подряд -> перестаём искать;
  на том же месте появился НОВЫЙ id -> это тот же человек: новый id наследует историю старого.

Модель работает только на кропах пропавших треков, поэтому на спокойной сцене не стоит ничего.
Логика отделена от модели: в тестах вместо LyingFinder — любая функция (image, box) -> список находок.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision.analytics.tracker import Track
from vision.inference.pose import iou

ROOT = Path(__file__).resolve().parents[3]


def crop_square(box, w: int, h: int, scale: float) -> tuple[int, int, int, int]:
    """Квадрат со стороной scale × больший размер рамки вокруг её центра, обрезанный краем кадра."""
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    r = max(box[2] - box[0], box[3] - box[1], 16.0) * scale / 2
    return int(max(0, cx - r)), int(max(0, cy - r)), int(min(w, cx + r)), int(min(h, cy + r))


def unrotate(points: np.ndarray, k: int, w: int, h: int) -> np.ndarray:
    """Точки (N, 2) из кропа, повёрнутого np.rot90(img, k), -> обратно в кроп w × h. k: 0, 1 (влево), 3 (вправо)."""
    x, y = points[:, 0], points[:, 1]
    if k == 1:
        return np.stack([w - y, x], 1)
    if k == 3:
        return np.stack([y, h - x], 1)
    return points.copy()


class LyingFinder:
    """Человек в кропе: pose-модель в трёх поворотах -> [(рамка, уверенность, скелет (17, 3))] в пикселях кадра."""

    _models: dict = {}                                   # одна модель на процесс, а не на камеру

    def __init__(self, weights: str = "weights/yolo26s-pose.pt", device: int | str = 0, imgsz: int = 384,
                 conf: float = 0.25, scale: float = 2.2, rotations=(0, 1, 3)):
        path = Path(weights) if Path(weights).is_absolute() else ROOT / weights
        key = (str(path), str(device))
        if key not in self._models:
            from ultralytics import YOLO
            self._models[key] = YOLO(str(path))
        self.model, self.scale, self.rotations = self._models[key], scale, tuple(rotations)
        self.kw = dict(imgsz=imgsz, conf=conf, device=device, quantize=16 if device != "cpu" else None, verbose=False)

    def __call__(self, image: np.ndarray, box) -> list[tuple[tuple, float, np.ndarray]]:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = crop_square(box, w, h, self.scale)
        crop = image[y1:y2, x1:x2]
        if min(crop.shape[:2]) < 16:
            return []
        ch, cw = crop.shape[:2]
        out = []
        ims = [np.ascontiguousarray(np.rot90(crop, k)) for k in self.rotations]
        for k, r in zip(self.rotations, self.model.predict(ims, **self.kw)):
            if r.boxes is None or r.keypoints is None:
                continue
            for b, c, kp in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.keypoints.data.cpu().numpy()):
                pts = unrotate(b.reshape(2, 2), k, cw, ch) + (x1, y1)
                kp = np.concatenate([unrotate(kp[:, :2], k, cw, ch) + (x1, y1), kp[:, 2:3]], 1).astype(np.float32)
                out.append(((float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()),
                             float(pts[:, 1].max())), float(c), kp))
        return out


@dataclass
class _Mem:
    box: tuple
    size: float                 # размер человека: больший размер рамки, запоминаем максимум последних
    born: float
    last: float                 # последний раз виден (трекером или поиском)
    lost_at: float | None = None
    tried: float = -1e9


class TrackRepair:
    def __init__(self, finder=None, find_dt: float = 0.25, min_age_s: float = 0.5, give_up_s: float = 2.0,
                 max_lost_s: float = 12.0, near: float = 0.9, max_per_frame: int = 3):
        self.finder = finder
        self.find_dt, self.min_age_s, self.give_up_s = find_dt, min_age_s, give_up_s
        self.max_lost_s, self.near, self.max_per_frame = max_lost_s, near, max_per_frame
        self.calls = 0                                   # сколько раз запускали поиск — для замера нагрузки
        self.reset()

    def reset(self) -> None:
        self.mem: dict[int, _Mem] = {}
        self.alias: dict[int, int] = {}                  # новый id трекера -> id, чью историю он продолжает

    def update(self, now: float, tracks, poses: dict, image) -> list[tuple[Track, np.ndarray | None, bool]]:
        """-> [(трек, скелет | None, найден поиском)]; id продолженных треков — прежние."""
        out, boxes, live = [], [], set()
        raw_ids = {t.track_id for t in tracks}
        for t in tracks:
            tid = self.alias.get(t.track_id, t.track_id)
            if t.track_id not in self.alias and t.track_id not in self.mem:
                tid = self._inherit(t, now, raw_ids) or t.track_id
                if tid != t.track_id:
                    self.alias[t.track_id] = tid
            if tid in live:                              # прежний и новый id сразу — это всё-таки двое
                self.alias.pop(t.track_id, None)
                tid = t.track_id
            live.add(tid)
            self._seen(tid, t.bbox, now, found=False)
            boxes.append(t.bbox)
            out.append((Track(tid, t.bbox, t.conf, t.cls), poses.get(t.track_id), False))
        if self.finder is not None and image is not None:
            lost = sorted((i for i in self.mem if i not in live), key=lambda i: -self.mem[i].last)
            used = 0
            for tid in lost:
                m = self.mem[tid]
                m.lost_at = now if m.lost_at is None else m.lost_at
                if (m.last - m.born < self.min_age_s or now - m.last > self.give_up_s or used >= self.max_per_frame
                        or now - m.lost_at > self.max_lost_s or now - m.tried < self.find_dt - 1e-6):
                    continue
                used, m.tried = used + 1, now
                self.calls += 1
                got = self._pick(m, self.finder(image, m.box), boxes)
                if got is not None:
                    box, conf, kp = got
                    self._seen(tid, box, now, found=True)
                    boxes.append(box)
                    out.append((Track(tid, box, conf, 0), kp, True))
        for tid in [i for i, m in self.mem.items() if now - m.last > self.max_lost_s]:
            del self.mem[tid]
            self.alias = {a: b for a, b in self.alias.items() if b != tid}
        return out

    def _seen(self, tid: int, box, now: float, found: bool) -> None:
        size = max(box[2] - box[0], box[3] - box[1])
        m = self.mem.get(tid)
        if m is None:
            self.mem[tid] = _Mem(tuple(box), size, now, now)
            return
        m.box, m.last, m.size = tuple(box), now, max(size, m.size * 0.98)
        if not found:
            m.lost_at = None

    def _dist(self, m: _Mem, box) -> float:
        """Расстояние между центрами в размерах человека."""
        dx = (box[0] + box[2] - m.box[0] - m.box[2]) / 2
        dy = (box[1] + box[3] - m.box[1] - m.box[3]) / 2
        return float(np.hypot(dx, dy) / max(m.size, 1e-3))

    def _pick(self, m: _Mem, found, boxes):
        ok = [f for f in found if self._dist(m, f[0]) <= self.near and all(iou(f[0], b) < 0.4 for b in boxes)
              and max(f[0][2] - f[0][0], f[0][3] - f[0][1]) >= 0.3 * m.size]
        return max(ok, key=lambda f: f[1] * (1 - 0.5 * self._dist(m, f[0])), default=None)

    def _inherit(self, t: Track, now: float, raw_ids: set) -> int | None:
        """Новый id возник там, где только что пропал старый, — тот же человек."""
        busy = raw_ids | {self.alias[a] for a in self.alias if a in raw_ids}
        size = max(t.bbox[2] - t.bbox[0], t.bbox[3] - t.bbox[1])
        c = [(self._dist(m, t.bbox), i) for i, m in self.mem.items() if i not in busy
             and now - m.last <= self.give_up_s and m.last - m.born >= self.min_age_s
             and 0.4 * m.size <= size <= 2.0 * m.size]
        d, i = min(c, default=(9.0, None))
        return i if d <= 0.6 else None
