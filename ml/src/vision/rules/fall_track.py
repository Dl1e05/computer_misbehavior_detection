"""Падение: не терять лежащего (FALL_V5.md, шаг 1 — главная причина пропусков).

Детектор плохо узнаёт лежащих: трек обрывается в момент падения, и «лежит и не встал» проверить нечем.
TrackRepair продолжает оборвавшийся трек:

  трек пропал (а не ушёл давно) -> раз в find_dt с вырезаем место вокруг последней рамки и ищем человека
  pose-моделью в трёх поворотах (0, +90°, −90°): лежащий после поворота выглядит стоящим;
  нашли -> трек продолжается с тем же id (рамка + скелет); не нашли give_up_s подряд -> перестаём искать;
  на том же месте появился НОВЫЙ id -> это тот же человек: новый id наследует историю старого.

Модель работает только на кропах пропавших треков, поэтому на спокойной сцене не стоит ничего; всех пропавших кадра
ищет одним прогоном, а через begin/finish — одним прогоном на все камеры пачки (SharedBatch). delay: true — поиск в фоновом потоке, общей пачкой для всех камер, находка применяется на
следующем кадре: разгружает узел в толпе, но на dev теряет около 1% найденных (FALL_V5.md).
Логика отделена от модели: в тестах вместо LyingFinder — любая функция (image, box) -> список находок.
"""
from __future__ import annotations

import logging
import queue
import threading
import weakref
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vision.analytics.tracker import Track
from vision.inference.fast import traced
from vision.inference.pose import iou

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]


class SharedBatch:
    """Заявки разных камер -> общий прогон модели, без потоков: считает всё тот, кому первому понадобился ответ.

    run(массив из n строк) -> n * k ответов подряд. Пачки режем по max_items, одну заявку не делим.
    Заявку держит только камера: забыла её (reset, новый кадр) — в прогон она уже не попадёт. Звать из одного потока.
    """

    def __init__(self, run, max_items: int = 256):
        self.run, self.max_items = run, max_items
        self._jobs: list[weakref.ref] = []

    def add(self, x: np.ndarray) -> "_Job":
        job = _Job(self, x)
        self._jobs = [r for r in self._jobs if r() is not None] + [weakref.ref(job)]
        return job

    def flush(self) -> None:
        refs, self._jobs = self._jobs, []
        part, n = [], 0
        for job in [j for j in (r() for r in refs) if j is not None]:
            if part and n + len(job.x) > self.max_items:
                self._count(part)
                part, n = [], 0
            part.append(job)
            n += len(job.x)
        if part:
            self._count(part)

    def _count(self, jobs: list["_Job"]) -> None:
        try:
            got = self.run(np.concatenate([j.x for j in jobs]))
            per, at = len(got) // sum(len(j.x) for j in jobs), 0
            for j in jobs:
                n = per * len(j.x)
                j.done(got[at:at + n])
                at += n
            return
        except Exception as err:
            if len(jobs) == 1:
                jobs[0].done(None, err)
                return
            log.warning("общий прогон на %d камер не удался, считаю по одной: %s", len(jobs), err)
        for j in jobs:                                         # ошибка достанется только той камере, чья она
            self._count([j])


class _Job:
    """Заявка одной камеры. result() отдаёт её ответ или бросает её ошибку."""

    def __init__(self, batch: SharedBatch, x: np.ndarray):
        self.batch, self.x, self.ready, self.got, self.error = batch, x, False, None, None

    def done(self, got, error: Exception | None = None) -> None:
        self.x, self.ready, self.got, self.error = None, True, got, error      # кропы людей больше не нужны

    def result(self):
        if not self.ready:
            self.batch.flush()
        if not self.ready:                                     # общий прогон прервали снаружи (Ctrl+C)
            raise RuntimeError("общий прогон прерван, ответа нет")
        if self.error is not None:
            raise self.error
        return self.got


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
    """Человек в кропе: pose-модель в трёх поворотах -> [(рамка, уверенность, скелет (17, 3))] в пикселях кадра.

    many() ищет всех пропавших кадра ОДНИМ прогоном: 9 кропов стоят почти столько же, сколько один
    (время уходит на запуск слоёв). Кроп сначала уменьшаем до imgsz, потом поворачиваем — так дешевле.
    """

    _models: dict = {}                                   # одна модель и один поток поиска на процесс, а не на камеру
    _workers: dict = {}
    _shared: dict = {}                                   # общие пачки всех камер (ask)
    MAX_CROPS = 12                                       # кропов в одном прогоне; каждый идёт в трёх поворотах

    def __init__(self, weights: str = "weights/yolo26s-pose.pt", device: int | str = 0, imgsz: int = 384,
                 conf: float = 0.25, scale: float = 2.2, rotations=(0, 1, 3)):
        import torch

        if device != "cpu" and not torch.cuda.is_available():   # узел без видеокарты (профиль ml-cpu)
            device = "cpu"
        path = Path(weights) if Path(weights).is_absolute() else ROOT / weights
        key = (str(path), str(device), imgsz)
        if key not in self._models:
            from ultralytics import YOLO
            y = YOLO(str(path))
            y.predict(np.zeros((imgsz, imgsz, 3), np.uint8), imgsz=imgsz, device=device,
                      quantize=16 if device != "cpu" else None, verbose=False)
            b = y.predictor.model                                 # слитые слои, FP16 на видеокарте
            self._models[key] = traced(b, (3, 3, imgsz, imgsz)), b.device, torch.float16 if b.fp16 else torch.float32
        self.model, self.scale, self.rotations = self._models[key], scale, tuple(rotations)
        self.imgsz, self.conf, self._torch, self._key = imgsz, conf, torch, (*key, conf, self.rotations)

    def __call__(self, image: np.ndarray, box) -> list[tuple[tuple, float, np.ndarray]]:
        return self.many(image, [box])[0]

    def many(self, image: np.ndarray, boxes) -> list[list[tuple[tuple, float, np.ndarray]]]:
        ims, info = self._crops(image, boxes)
        return self._found(len(boxes), info, self._detect(ims) if len(info) else [])

    def submit(self, image: np.ndarray, boxes):
        """many() в отдельном потоке -> функция, которая дождётся ответа. Поиски разных камер идут общей пачкой."""
        ims, info = self._crops(image, boxes)                  # кадр дальше не нужен: его могут перерисовать
        if not info:
            return lambda: [[] for _ in boxes]
        if self._key not in self._workers:
            self._workers[self._key] = _Worker(self._detect)
        job = self._workers[self._key].submit(ims)
        return lambda: self._found(len(boxes), info, job.result())

    def ask(self, image: np.ndarray, boxes):
        """many() одной пачкой на все камеры -> функция, которая отдаст ответ. Прогон — при первом вопросе."""
        ims, info = self._crops(image, boxes)
        if not info:
            return lambda: [[] for _ in boxes]
        if self._key not in self._shared:
            self._shared[self._key] = SharedBatch(self._detect, self.MAX_CROPS)
        job = self._shared[self._key].add(ims)
        return lambda: self._found(len(boxes), info, job.result())

    def _crops(self, image, boxes) -> tuple[np.ndarray | None, list]:
        h, w = image.shape[:2]
        ims, info = [], []
        for i, box in enumerate(boxes):
            x1, y1, x2, y2 = crop_square(box, w, h, self.scale)
            if min(x2 - x1, y2 - y1) < 16:
                continue
            im, r, px, py = _letterbox(image[y1:y2, x1:x2], self.imgsz)
            ims.append(im)
            info += [(i, k, r, px, py, x1, y1, x2, y2) for k in self.rotations]
        return (np.stack(ims) if ims else None), info

    def _found(self, n: int, info, dets) -> list[list]:
        """Находки из кропов 384 × 384 -> в пиксели кадра, по людям, которых искали."""
        out = [[] for _ in range(n)]
        for (i, k, r, px, py, x1, y1, x2, y2), det in zip(info, dets):
            for d in det:
                kp = d[6:].reshape(-1, 3)
                pts = unrotate(np.concatenate([d[:4].reshape(2, 2), kp[:, :2]]), k, self.imgsz, self.imgsz)
                pts = (pts - (px, py)) / r + (x1, y1)
                pts = np.stack([pts[:, 0].clip(x1, x2), pts[:, 1].clip(y1, y2)], 1)
                out[i].append(((float(pts[:2, 0].min()), float(pts[:2, 1].min()), float(pts[:2, 0].max()),
                                float(pts[:2, 1].max())), float(d[4]),
                               np.concatenate([pts[2:], kp[:, 2:3]], 1).astype(np.float32)))
        return out

    def _detect(self, ims: np.ndarray) -> list[np.ndarray]:
        """(n, imgsz, imgsz, 3) BGR -> по массиву (людей, 6 + 17*3) на каждый поворот каждого кропа, в его пикселях."""
        from torchvision.ops import batched_nms

        t = self._torch
        with t.inference_mode():
            net, device, dtype = self.model
            x = t.from_numpy(ims).to(device).permute(0, 3, 1, 2).flip(1)
            x = t.stack([t.rot90(x, k, (2, 3)) for k in self.rotations], 1).flatten(0, 1)   # поворачивает видеокарта
            pred = net(x.to(dtype).div_(255))                                  # (n, 4 + 1 + 51, якорей)
            i, j = t.nonzero(pred[:, 4] > self.conf, as_tuple=True)
            got = t.cat([i[:, None].float(), pred[i, :, j].float()], 1).cpu()   # одна пересылка с видеокарты на всех
            xy, half = got[:, 1:3], got[:, 3:5] / 2
            box = t.cat([xy - half, xy + half], 1)
            keep = batched_nms(box, got[:, 5], got[:, 0], 0.5)
            rows = t.cat([box, got[:, 5:6], t.zeros(len(got), 1), got[:, 6:]], 1)[keep].numpy()
            img = got[keep, 0].numpy()
        return [rows[img == k] for k in range(len(ims) * len(self.rotations))]


class _Worker:
    """Поток поиска: забирает всё, что накопилось от разных камер, и считает одной пачкой."""

    def __init__(self, detect, max_crops: int = 12):
        self.detect, self.max_crops, self.q = detect, max_crops, queue.Queue()
        threading.Thread(target=self._loop, name="lying-finder", daemon=True).start()

    def submit(self, ims: np.ndarray) -> Future:
        f = Future()
        self.q.put((ims, f))
        return f

    def _loop(self) -> None:
        while True:
            jobs = [self.q.get()]
            while sum(len(j[0]) for j in jobs) < self.max_crops:
                try:
                    jobs.append(self.q.get_nowait())
                except queue.Empty:
                    break
            try:
                got = self.detect(np.concatenate([j[0] for j in jobs]))
                at = 0
                per = len(got) // sum(len(j[0]) for j in jobs)     # поворотов на кроп
                for ims, f in jobs:
                    f.set_result(got[at:at + per * len(ims)])
                    at += per * len(ims)
            except Exception as err:                           # ошибку увидит правило, поток живёт дальше
                for _, f in jobs:
                    if not f.done():
                        f.set_exception(err)


def _letterbox(im: np.ndarray, size: int) -> tuple[np.ndarray, float, int, int]:
    """Кроп -> квадрат size с серыми полями: (картинка, масштаб, поле слева, поле сверху)."""
    import cv2

    h, w = im.shape[:2]
    r = size / max(h, w)
    nw, nh = max(1, round(w * r)), max(1, round(h * r))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = (size - nw) // 2, (size - nh) // 2
    out[py:py + nh, px:px + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, r, px, py


@dataclass
class _Mem:
    box: tuple
    size: float                 # размер человека: больший размер рамки, запоминаем максимум последних
    born: float
    last: float                 # последний раз виден (трекером или поиском)
    lost_at: float | None = None
    tried: float = -1e9


@dataclass
class _Half:
    """Кадр между begin и finish: треки уже разобраны, находок ещё нет."""
    now: float
    out: list
    boxes: list
    live: set
    due: list                   # кого искали
    answer: object              # функция -> находки на каждого из due


class TrackRepair:
    def __init__(self, finder=None, find_dt: float = 0.25, min_age_s: float = 0.5, give_up_s: float = 2.0,
                 max_lost_s: float = 12.0, near: float = 0.9, max_per_frame: int = 3, delay: bool = False):
        self.finder = finder
        self.find_dt, self.min_age_s, self.give_up_s = find_dt, min_age_s, give_up_s
        self.max_lost_s, self.near, self.max_per_frame = max_lost_s, near, max_per_frame
        self.delay = delay                               # искать в фоне, находку применить на следующем кадре
        self.calls = self.batches = 0                    # сколько людей искали и за сколько заявок (с prepare прогонов меньше)
        self.reset()

    def reset(self) -> None:
        self.mem: dict[int, _Mem] = {}
        self.pending = None                              # (кого искали, ждать ответ) — только с delay
        self.half: _Half | None = None                   # начатый begin кадр; забыли его — забыта и заявка на поиск
        self.alias: dict[int, int] = {}                  # новый id трекера -> id, чью историю он продолжает

    def update(self, now: float, tracks, poses: dict, image) -> list[tuple[Track, np.ndarray | None, bool]]:
        """-> [(трек, скелет | None, найден поиском)]; id продолженных треков — прежние."""
        self.half = None
        return self._apply(self._start(now, tracks, poses, image, self._search_now))

    def begin(self, now: float, tracks, poses: dict, image) -> None:
        """Первая половина update: разобрать треки и заявить поиск в общую пачку камер. Находки применит finish()."""
        self.half = None
        self.half = self._start(now, tracks, poses, image, self._ask)

    def finish(self) -> list[tuple[Track, np.ndarray | None, bool]]:
        """Вторая половина: дождаться находок ЭТОГО ЖЕ кадра и применить их. Возвращает то же, что update."""
        half, self.half = self.half, None
        if half is None:
            raise RuntimeError("TrackRepair.finish без begin")
        return self._apply(half)

    def _start(self, now: float, tracks, poses: dict, image, search) -> _Half:
        out, boxes, live = [], [], set()
        due, answer = [], lambda: []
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
            for tid in lost:
                m = self.mem[tid]
                m.lost_at = now if m.lost_at is None else m.lost_at
                if (m.last - m.born < self.min_age_s or now - m.last > self.give_up_s or len(due) >= self.max_per_frame
                        or now - m.lost_at > self.max_lost_s or now - m.tried < self.find_dt - 1e-6):
                    continue
                m.tried = now
                due.append(tid)
            self.calls += len(due)
            self.batches += bool(due)
            if self.delay:
                ready, self.pending = self.pending, (due, self._submit(due, image)) if due else None
                due, answer = ready or ([], answer)
            else:
                answer = search(due, image)
        return _Half(now, out, boxes, live, due, answer)

    def _apply(self, half: _Half) -> list[tuple[Track, np.ndarray | None, bool]]:
        now, out, boxes = half.now, half.out, half.boxes
        for tid, found in zip(half.due, half.answer()):               # ищем всех разом, выбираем по очереди
            m = self.mem.get(tid)
            if m is None or tid in half.live:                         # пока искали, трекер нашёл сам
                continue
            got = self._pick(m, found, boxes)
            if got is not None:
                box, conf, kp = got
                self._seen(tid, box, now, found=True)
                boxes.append(box)
                out.append((Track(tid, box, conf, 0), kp, True))
        for tid in [i for i, m in self.mem.items() if now - m.last > self.max_lost_s]:
            del self.mem[tid]
            self.alias = {a: b for a, b in self.alias.items() if b != tid}
        return out

    def _search(self, due: list[int], image) -> list[list]:
        boxes = [self.mem[i].box for i in due]
        if not boxes:
            return []
        many = getattr(self.finder, "many", None)
        return many(image, boxes) if many else [self.finder(image, b) for b in boxes]

    def _search_now(self, due: list[int], image):
        got = self._search(due, image)
        return lambda: got

    def _ask(self, due: list[int], image):
        ask = getattr(self.finder, "ask", None)
        return ask(image, [self.mem[i].box for i in due]) if ask and due else self._search_now(due, image)

    def _submit(self, due: list[int], image):
        submit = getattr(self.finder, "submit", None)
        if submit:
            return submit(image, [self.mem[i].box for i in due])
        return self._search_now(due, image)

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
