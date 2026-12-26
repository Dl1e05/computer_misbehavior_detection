"""«Унесли с места»: имущество университета, у которого владелец — место (стол, стойка), а не человек.

Монитор, клавиатура, ноутбук стоят в зоне всегда, и «кто принёс» не видел никто. Поэтому в зоне ведём список
того, что в ней стоит, и ждём пропажи:
- СТОИТ НА МЕСТЕ: предмет виден детектору в зоне на одном месте learn_s — запоминаем рамку и картинку места;
- НА МЕСТЕ ЛИ: есть рамка того же класса там же ИЛИ место выглядит как раньше (детектор моргает, особенно на
  мелких вещах, — по одной пропавшей рамке решать нельзя);
- НЕ ЗНАЕМ: место заслоняет человек — ждём, пока откроется;
- УНЕСЛИ: место открыто, вещи нет и картинка другая gone_s подряд, а рядом незадолго до пропажи был человек ->
  событие; участник — кто был ближе всех в последний момент;
- ПЕРЕСТАВИЛИ: такой же предмет встал в этой же зоне на новом месте уже ПОСЛЕ пропажи и стоит settle_s — не событие.
  Не в счёт: стоявшие рядом и раньше, проносимые мимо, другого размера, дальше moved_k размеров вещи;
- СВЕТ / КАМЕРА: вместе с местом изменилась и его окрестность — меняется вся сцена, эталон берём заново.
Кто взял, свой или чужой, правило не знает: это сигнал «проверьте» для зон с имуществом; время охраны — расписание
зоны («после занятий»). На столах студентов не включать: там ноутбуки уносят хозяева.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from vision.analytics.objects import _center, _iou, _overlap, _patch, _rect_dist, _similar, _size


def _ring(image, bbox, k: float = 0.6) -> np.ndarray | None:
    """Окрестность места без самого места: по ней отличаем «унесли вещь» от «изменилась вся сцена»."""
    if image is None:
        return None
    h, w = image.shape[:2]
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x1, y1 = int(max(0, bbox[0] - k * bw)), int(max(0, bbox[1] - k * bh))
    x2, y2 = int(min(w, bbox[2] + k * bw)), int(min(h, bbox[3] + k * bh))
    if x2 - x1 < 8 or y2 - y1 < 8:
        return None
    p = cv2.resize(cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA)
    p = cv2.GaussianBlur(p, (3, 3), 0).astype(np.float32)
    sx, sy = 48 / (x2 - x1), 48 / (y2 - y1)
    mask = np.ones((48, 48), bool)
    mask[int(max(0, (bbox[1] - y1) * sy)):int(np.ceil((bbox[3] - y1) * sy)),
         int(max(0, (bbox[0] - x1) * sx)):int(np.ceil((bbox[2] - x1) * sx))] = False
    v = p[mask]
    return v - v.mean() if v.size >= 100 else None


@dataclass
class _Item:
    cls_name: str
    bbox: tuple
    conf: float
    since: datetime                                  # с какого момента стоит здесь
    last_seen: datetime                              # когда последний раз был точно на месте
    home: bool = False                               # простоял learn_s — числится в зоне
    patch: np.ndarray | None = None
    ring: np.ndarray | None = None
    gone_since: datetime | None = None
    hidden_until: datetime | None = None             # когда место последний раз было заслонено
    person: tuple | None = None                      # (трек, когда) — последний человек у места


@dataclass
class Gone:
    zone_id: str
    item: _Item
    person: object


@dataclass
class _Place:
    items: list[_Item] = field(default_factory=list)


class PlaceWatcher:
    def __init__(self, params: dict):
        p = params
        self.classes = set(p.get("classes", ["monitor", "keyboard", "laptop"]))
        self.min_conf = float(p.get("min_conf", 0.25))
        self.learn_s = float(p.get("learn_s", 60.0))
        self.gone_s = float(p.get("gone_s", 10.0))
        self.near_k = float(p.get("near_k", 0.5))            # «у места» = ближе стольких своих ростов
        self.person_window_s = float(p.get("person_window_s", 30.0))
        self.same_place = float(p.get("same_place", 0.6))    # место выглядит так же — вещь на месте
        self.same_ring = float(p.get("same_ring", 0.5))      # окрестность изменилась сильнее — дело не в вещи
        self.forget_s = float(p.get("forget_s", 20.0))       # не дождались learn_s и не видно — не учитываем
        self.moved_k = float(p.get("moved_k", 5.0))          # переставили — не дальше стольких размеров вещи
        self.settle_s = float(p.get("settle_s", 3.0))        # переставленная вещь стоит на новом месте хотя бы столько
        self.places: dict[str, _Place] = {}

    def reset(self) -> None:
        self.places.clear()

    def resume(self, now: datetime) -> None:
        """Камера снова видит (rules/scene_guard.py): отсчёт пропажи — заново, эталоны мест прежние."""
        for place in self.places.values():
            for it in place.items:
                it.last_seen, it.gone_since = now, None

    def update(self, zones: list, ctx) -> list[Gone]:
        now, names, out = ctx.ts, ctx.object_names or {}, []
        if ctx.objects is None:                               # на этом кадре предметы не искали
            return out
        people = list(ctx.tracks)
        seen = [(names.get(int(t.cls), str(int(t.cls))), t) for t in ctx.objects if t.conf >= self.min_conf]
        seen = [(n, t) for n, t in seen if n in self.classes]
        for zone in zones:
            place = self.places.setdefault(zone.zone_id, _Place())
            inside = []
            for n, t in seen:
                cx, cy = _center(t.bbox)
                if zone.contains(cx / ctx.frame_w, cy / ctx.frame_h):
                    inside.append((n, t))
            out += [Gone(zone.zone_id, it, who) for it, who in self._zone(place, inside, people, ctx.image, now)
                    if zone.armed(now)]
        return out

    def _could_be(self, x: _Item, it: _Item) -> bool:
        """x — та же вещь, но переставленная: тот же класс, похожий размер, недалеко от прежнего места."""
        a, b = _size(x.bbox), _size(it.bbox)
        (ax, ay), (bx, by) = _center(x.bbox), _center(it.bbox)
        return x.cls_name == it.cls_name and 0.5 <= a / b <= 2.0 and float(np.hypot(ax - bx, ay - by)) <= self.moved_k * b

    def _zone(self, place: _Place, inside: list, people: list, image, now: datetime) -> list[tuple[_Item, object]]:
        free = list(inside)
        out, keep = [], []
        for it in place.items:
            hit = max((o for o in free if o[0] == it.cls_name), key=lambda o: _iou(o[1].bbox, it.bbox), default=None)
            blocked = any(_overlap(it.bbox, t.bbox) for t in people)
            c = _center(it.bbox)
            near = [t for t in people if _rect_dist(c, t.bbox) <= self.near_k * max(t.bbox[3] - t.bbox[1], 1.0)]
            if near and it.gone_since is None:                # после пропажи подошедшие уже ни при чём
                it.person = (min(near, key=lambda t: _rect_dist(c, t.bbox)), now)
            if hit is not None and _iou(hit[1].bbox, it.bbox) >= 0.4:
                free.remove(hit)
                it.conf, it.last_seen, it.gone_since = hit[1].conf, now, None
                if not it.home and (now - it.since).total_seconds() >= self.learn_s:
                    it.home = True
                if not blocked:
                    it.patch, it.ring = _patch(image, it.bbox), _ring(image, it.bbox)
                keep.append(it)
                continue
            if blocked:
                keep.append(it)                               # место заслонено — не знаем
                it.hidden_until = now
                continue
            if not it.home:                                   # ещё не числится: моргнул — подождём, пропал — забыли
                if (now - max(it.last_seen, it.hidden_until or it.last_seen)).total_seconds() <= self.forget_s:
                    keep.append(it)
                continue
            here = _patch(image, it.bbox)
            if it.patch is None or here is None or _similar(here, it.patch) >= self.same_place:
                it.last_seen, it.gone_since = now, None
                keep.append(it)
                continue
            bw, bh = it.bbox[2] - it.bbox[0], it.bbox[3] - it.bbox[1]
            around = (it.bbox[0] - 0.6 * bw, it.bbox[1] - 0.6 * bh, it.bbox[2] + 0.6 * bw, it.bbox[3] + 0.6 * bh)
            crowded = any(_overlap(around, t.bbox) for t in people)      # человек в окрестности её и «меняет»
            ring = None if crowded else _ring(image, it.bbox)
            if it.ring is not None and ring is not None and _similar(ring, it.ring) < self.same_ring:
                it.gone_since = None                          # изменилась вся сцена: свет, камера, перестановка стола
                if (now - it.last_seen).total_seconds() <= self.forget_s:
                    keep.append(it)
                continue
            it.gone_since = it.gone_since or now
            if (now - it.gone_since).total_seconds() < self.gone_s:
                keep.append(it)
                continue
            new = [x for x in place.items if x is not it and x.since >= it.last_seen and self._could_be(x, it)]
            moved = any((x.last_seen - x.since).total_seconds() >= self.settle_s for x in new)
            if not moved and any((now - x.last_seen).total_seconds() <= 1.0 for x in new):
                keep.append(it)                               # такую же вещь видно на новом месте — встанет или унесут
                continue
            if not moved and it.person is not None \
                    and (it.gone_since - it.person[1]).total_seconds() <= self.person_window_s:
                out.append((it, it.person[0]))
        place.items = keep
        for n, t in free:                                     # новая вещь в зоне — начинаем отсчёт
            if not any(_iou(t.bbox, it.bbox) >= 0.4 and it.cls_name == n for it in place.items):
                place.items.append(_Item(n, tuple(t.bbox), t.conf, now, now, patch=_patch(image, t.bbox),
                                         ring=_ring(image, t.bbox)))
        return out
