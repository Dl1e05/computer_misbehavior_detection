"""Слежение за предметами (рюкзак, сумка, чемодан, ноутбук) и их «владельцами» — общая логика
для правил abandoned_object и object_taken (шаг 11, пакет B).

Для каждого предмета (трек детектора предметов):
- неподвижен — центр сместился меньше static_move его размера за static_s; иначе его несут;
- «рядом» — человек ближе near_k своих ростов от центра предмета (0, если предмет внутри рамки);
- ВЛАДЕЛЕЦ — кто был рядом, когда предмет поставили (ближайший); запоминаем его внешний вид
  (цветовую гистограмму одежды — не лицо и не биометрия), чтобы узнать, если трекер сменил ему ID;
- кто-то стоит рядом attend_s подряд, а владельца нет — он становится «присматривающим» владельцем
  (сменился ID владельца, сумка у ног сидящего, друг посторожил);
- ПРИНЕСЁН: предмет видели в движении вместе с человеком (его несли). Предметы, которые с самого
  начала стоят в кадре (ноутбуки на столах, стулья, которые детектор принял за сумку), — часть сцены:
  без этого любая офисная камера через abandon_s после старта давала бы тревоги (замер на RWF-2000);
- ОСТАВЛЕН: принесённый предмет неподвижен и без присмотра abandon_s -> abandoned_object (одно на эпизод);
- ЗАБРАЛ ДРУГОЙ: принесённый и поставленный предмет с известным владельцем поехал вместе с человеком,
  который не владелец (и не похож
  на него), а владельца рядом нет -> событие object_taken. Это сигнал на проверку, не доказательство
  кражи (решение BE). Если предмет просто исчез рядом с чужим, ждём confirm_s: снова появился на
  месте (его заслоняли) — отбой; нет, а человек ушёл — object_taken;
- пропавший неподвижный предмет помним ghost_s: появился снова примерно там же — продолжает историю.
- ВЕЩЬ ИЗ СЦЕНЫ (known_s > 0, по умолчанию выключено): предмет, простоявший на месте known_s, защищён, даже если
  не видели, как его принесли (ноутбук на столе, THEFT_YT.md). Владелец — кто пробыл рядом known_owner_s подряд (вор
  у стола стоит секунды), иначе — само место. На чёрно-белой (ночной) картинке по одежде никого не узнаём. Против морганий детектора: место вещи сравниваем с картинкой до пропажи — не изменилось, значит вещь там.
- reid: {weights, thr} — вместо цвета одежды готовая модель узнавания людей (inference/reid.py, REID_V1.md). Главный признак всё
  равно номер трека: внешность — только если трекер человека потерял.
- ПОЯВИЛАСЬ ПРИ НАС (appear_s > 0, OBJECTS_V3.md): место было пустым, рядом был человек, теперь там стоит вещь — он хозяин, вещь
  под охраной сразу, known_s не ждём. Пустым ли было место, решаем по картинке (scene_memory.py), а не по детектору: он моргает.
- ПОДАЛИ ХОЗЯИНУ (handover_s > 0): хозяин в кадре — ждём, не донесут ли вещь до него; донесли — сигнала нет.
Ограничения: мелкие предметы YOLO26n находит плохо; владелец определяется по треку — при плотной
толпе и долгих перекрытиях возможны ошибки (поэтому — сигнал на проверку).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from vision.analytics.scene_memory import SceneMemory, changed, crop
from vision.rules.base import Detection, Participant, RuleContext

ABANDONED, TAKEN = "abandoned_object", "object_taken"
STILL_S, STILL = 3.0, 0.9          # лежащая вещь столько секунд выглядит одинаково (телефон в руке — нет)


def _center(b) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _size(b) -> float:
    return max(b[2] - b[0], b[3] - b[1], 1.0)


def _rect_dist(p, b) -> float:
    """Расстояние от точки до прямоугольника (0 — внутри)."""
    dx = max(b[0] - p[0], 0.0, p[0] - b[2])
    dy = max(b[1] - p[1], 0.0, p[1] - b[3])
    return float(np.hypot(dx, dy))


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def appearance(image, bbox) -> np.ndarray | None:
    """Цвет одежды: HSV-гистограмма рамки человека (без верхних 20% — там голова)."""
    if image is None:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(max(0, bbox[0])), int(max(0, bbox[1])), int(min(w, bbox[2])), int(min(h, bbox[3])))
    y1 = y1 + (y2 - y1) // 5
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    hsv = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(hist, hist).flatten()


def _patch(image, bbox) -> np.ndarray | None:
    """Место предмета: серый кусок 32×32 без средней яркости (чтобы не мешал свет)."""
    if image is None:
        return None
    h, w = image.shape[:2]
    x1, y1, x2, y2 = (int(max(0, bbox[0])), int(max(0, bbox[1])), int(min(w, bbox[2])), int(min(h, bbox[3])))
    if x2 - x1 < 4 or y2 - y1 < 4:
        return None
    gray = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    p = cv2.GaussianBlur(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA), (3, 3), 0).astype(np.float32)
    return p - p.mean()


def _similar(a: np.ndarray, b: np.ndarray) -> float:
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def _overlap(a, b) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


@dataclass
class _Obj:
    obj_id: int
    cls_name: str
    bbox: tuple
    conf: float
    first_seen: datetime
    last_seen: datetime
    hist: deque = field(default_factory=deque)            # (ts, cx, cy, size)
    static_since: datetime | None = None
    placed: bool = False                                  # стоял неподвижно с владельцем/без — «поставлен»
    brought: bool = False                                 # видели, как его несли (иначе — часть сцены)
    owner: int | None = None
    owner_look: np.ndarray | None = None
    owner_near_at: datetime | None = None
    near_since: dict = field(default_factory=dict)        # person_id -> с какого момента рядом
    unattended_since: datetime | None = None
    alerted_abandoned: bool = False
    alerted_taken: bool = False
    vanish_suspect: tuple | None = None                   # (person_id, с какого момента)
    last_near: dict = field(default_factory=dict)         # person_id -> когда последний раз рядом
    known: bool = False                                   # простоял known_s — вещь из сцены
    home: tuple | None = None                             # где стояла вещь из сцены
    patch: np.ndarray | None = None                       # как выглядело её место
    seen_people: dict = field(default_factory=dict)       # person_id -> последний трек (мог уже уйти из кадра)
    before: tuple | None = None                           # сцена до появления вещи; None — уже решили или не знаем
    bringer: tuple | None = None                          # (person_id, внешность) — кто был рядом, когда вещь появилась
    open_shot: tuple | None = None                        # (ts, рамка, картинка) — место впервые открыто: шевелится ли вещь
    appeared: bool = False                                # появилась при нас — под охраной без known_s


class ObjectWatcher:
    def __init__(self, camera_id: str, params: dict):
        p = params
        self.camera_id = camera_id
        self.classes = set(p.get("classes", ["backpack", "handbag", "suitcase", "laptop"]))
        self.min_conf = float(p.get("min_conf", 0.25))
        self.abandon_s = float(p.get("abandon_s", 30.0))
        self.attend_s = float(p.get("attend_s", 5.0))
        self.near_k = float(p.get("near_k", 1.0))
        self.static_s = float(p.get("static_s", 2.0))
        self.static_move = float(p.get("static_move", 0.3))
        self.confirm_s = float(p.get("confirm_s", 2.0))
        self.ghost_s = float(p.get("ghost_s", 30.0))
        self.same_look = float(p.get("same_look", 0.35))     # расстояние Бхаттачарьи: меньше — тот же человек
        r = p.get("reid") or {}
        self.reid, self.reid_thr = None, float(r.get("thr", 0.674))
        if r:
            from vision.inference.reid import load
            self.reid = load(r["weights"])
        self._looks: dict[int, tuple] = {}                    # трек -> (когда, вектор): чаще раза в секунду не считаем
        self.known_s = float(p.get("known_s", 0.0))          # 0 — только принесённые при нас
        self.known_owner_s = float(p.get("known_owner_s", 20.0))
        self.same_place = float(p.get("same_place", 0.7))    # место выглядит так же — вещь не унесли
        self.appear_s = float(p.get("appear_s", 0.0))        # 0 — выключено; за столько секунд до появления смотрим на место
        self.scene = SceneMemory(self.appear_s) if self.appear_s > 0 else None
        self._people: deque = deque()                         # (ts, люди) за appear_s: принёс и уже отошёл
        self.handover_s = float(p.get("handover_s", 0.0))    # 0 — выключено
        self.pending: list[dict] = []                         # сигналы ждут, не донесут ли вещь хозяину
        self.objs: dict[int, _Obj] = {}
        self.ghosts: list[_Obj] = []
        self._next_virtual = 1_000_000

    def reset(self) -> None:
        self.objs.clear()
        self.ghosts.clear()
        self._looks.clear()
        self.pending.clear()
        self._forget_scene()

    def _forget_scene(self) -> None:
        self._people.clear()
        if self.scene is not None:
            self.scene.reset()

    def resume(self, now: datetime) -> None:
        """Камера снова видит (rules/scene_guard.py): вещи ждём на прежних местах, трекер мог сменить им номера.

        Только те, что до паузы простояли attend_s: сумка, с которой прохожий замер на секунду, за паузу ушла, а на её
        месте уже чужая — вышла бы «кража» (tamper_test.mp4, 25.12)."""
        for o in self.objs.values():
            stood = (o.last_seen - o.static_since).total_seconds() if o.static_since else 0.0
            if o.placed and not o.alerted_taken and stood >= self.attend_s:
                o.last_seen, o.vanish_suspect = now, None
                o.hist.clear()
                o.near_since.clear()
                self.ghosts.append(o)
        self.objs.clear()
        self._forget_scene()

    # ---------- вспомогательное ----------

    def _near(self, o: _Obj, persons) -> list:
        c = _center(o.bbox)
        out = []
        for t in persons:
            height = max(t.bbox[3] - t.bbox[1], 1.0)
            if _rect_dist(c, t.bbox) <= self.near_k * height:
                out.append(t)
        return out

    def _look(self, image, t, now: datetime) -> np.ndarray | None:
        if self.known_s > 0 and image is not None:             # ночная камера: цвета нет, все «похожи»
            small = cv2.resize(image, (64, 36), interpolation=cv2.INTER_AREA)
            if float(cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean()) < 20:
                return None
        if self.reid is None or image is None:
            return appearance(image, t.bbox)
        ts, vec = self._looks.get(t.track_id, (None, None))
        if ts is None or (now - ts).total_seconds() >= 1.0:
            vec = self.reid(image, t.bbox)
            self._looks = {k: v for k, v in self._looks.items() if (now - v[0]).total_seconds() < 1.0}
            self._looks[t.track_id] = (now, vec)
        return vec

    def _same_person(self, o: _Obj, t, image, now: datetime) -> bool:
        if o.owner is not None and t.track_id == o.owner:
            return True
        if o.owner_look is None or image is None:
            return False
        look = self._look(image, t, now)
        if self.reid is not None:
            return look is not None and float(o.owner_look @ look) > self.reid_thr
        return look is not None and cv2.compareHist(o.owner_look, look, cv2.HISTCMP_BHATTACHARYYA) < self.same_look

    def _set_owner(self, o: _Obj, t, image, now: datetime) -> None:
        o.owner = t.track_id
        look = self._look(image, t, now)
        if look is not None:
            o.owner_look = look

    def _detection(self, kind: str, o: _Obj, ctx: RuleContext, people, conf: float, details: dict) -> Detection:
        return Detection(
            incident_type=kind, event_type="detection", camera_id=self.camera_id, occurred_at=ctx.ts,
            confidence=round(float(np.clip(conf, 0.0, 1.0)), 3),
            participants=[Participant(t.track_id, ctx.norm_bbox(t.bbox), round(t.conf, 3)) for t in people],
            bbox=tuple(round(v, 4) for v in ctx.norm_bbox(o.bbox)),
            extra={"object_class": o.cls_name, **details, **({"_obj": o} if self.handover_s > 0 and kind == TAKEN else {})})

    # ---------- основной цикл ----------

    def update(self, ctx: RuleContext) -> list[Detection]:
        now = ctx.ts
        names = ctx.object_names or {}
        persons = list(ctx.tracks)
        by_id = {t.track_id: t for t in persons}
        out: list[Detection] = []
        seen = set()
        for t in ctx.objects or []:
            name = names.get(int(t.cls), str(int(t.cls)))
            if name not in self.classes or t.conf < self.min_conf:
                continue
            o = self.objs.get(t.track_id) or self._inherit(t, name, ctx, persons)
            o.bbox, o.conf, o.last_seen = t.bbox, t.conf, now
            seen.add(o.obj_id)
            out += self._step(o, ctx, persons, by_id)
        # пропавшие предметы: проверить «унесли?», неподвижные — в призраки
        for oid in [k for k in self.objs if k not in seen]:
            o = self.objs[oid]
            out += self._vanished(o, ctx, persons, by_id)
        self.ghosts = [g for g in self.ghosts if (now - g.last_seen).total_seconds() <= self.ghost_s]
        if self.scene is not None:
            self.scene.add(now, ctx.image, persons)
            self._people.append((now, persons))
            while (now - self._people[0][0]).total_seconds() > self.appear_s:
                self._people.popleft()
        return self._handover(out, ctx, persons) if self.handover_s > 0 else out

    # ---------- «подай ноут» ----------

    def _handover(self, new: list[Detection], ctx: RuleContext, persons) -> list[Detection]:
        now, out = ctx.ts, []
        for d in new:
            o = d.extra.pop("_obj", None)
            owner = None if o is None else next((t for t in persons if self._same_person(o, t, ctx.image, now)), None)
            taker = d.participants[0].track_id if d.participants else None
            if owner is None or taker is None or owner.track_id == taker:
                out.append(d)                                 # хозяина в кадре нет — ждать некого
            else:
                self.pending.append({"d": d, "owner": owner.track_id, "taker": taker, "since": now, "together": None})
        by_id, wait = {t.track_id: t for t in persons}, []
        for p in self.pending:
            a, b = by_id.get(p["owner"]), by_id.get(p["taker"])
            close = a is not None and b is not None and _rect_dist(_center(b.bbox), a.bbox) <= 0.5 * (a.bbox[3] - a.bbox[1])
            p["together"] = (p["together"] or now) if close else None
            if close and (now - p["together"]).total_seconds() >= 1.0:   # не прошёл мимо, а подошёл
                continue
            if not close and (now - p["since"]).total_seconds() >= self.handover_s:
                out.append(p["d"])
            else:
                wait.append(p)
        self.pending = wait
        return out

    def _inherit(self, t, name: str, ctx: RuleContext, persons) -> _Obj:
        """Новый трек предмета: если там же недавно пропал такой же — это он (заслоняли)."""
        now = ctx.ts
        best = max((g for g in self.ghosts if g.cls_name == name), key=lambda g: _iou(g.bbox, t.bbox), default=None)
        if best is not None and _iou(best.bbox, t.bbox) >= 0.3:
            self.ghosts.remove(best)
            best.obj_id, best.vanish_suspect = t.track_id, None
            self.objs[t.track_id] = best
            return best
        o = _Obj(t.track_id, name, t.bbox, t.conf, now, now)
        self.objs[t.track_id] = o
        if self.scene is not None:
            o.before = self.scene.before(now)
            if o.before is not None:
                self._find_bringer(o, ctx, persons)
        return o

    def _find_bringer(self, o: _Obj, ctx: RuleContext, persons) -> None:
        c = _center(o.bbox)
        for people in [persons] + [ps for _, ps in reversed(self._people)]:          # рядом сейчас или только что отошёл
            near = self._near(o, people)
            if near:
                t = min(near, key=lambda t: _rect_dist(c, t.bbox))
                here = next((x for x in persons if x.track_id == t.track_id), None)   # ещё в кадре — запомним, как выглядит
                o.bringer = (t.track_id, self._look(ctx.image, here, ctx.ts) if here is not None else None)
                return

    def _appeared(self, o: _Obj, ctx: RuleContext, persons) -> None:
        """Вещь стоит, место открыто: было ли оно пустым до неё. Решаем один раз."""
        if o.bringer is None:
            self._find_bringer(o, ctx, persons)
        if ctx.image is None or any(_overlap(o.bbox, t.bbox) for t in persons):
            return                                             # место заслонено — подождём, снимок «до» у нас есть
        if (ctx.ts - o.static_since).total_seconds() < self.attend_s:
            return                                             # остановился с чемоданом и покатил дальше — ещё не «положил»
        x1, y1, x2, y2 = o.bbox
        h, w = ctx.image.shape[:2]
        if min(x1, y1) <= 2 or x2 >= w - 2 or y2 >= h - 2:
            return                                             # видна не вся: по обрезку у края кадра не судим
        view = self.scene.view(ctx.image)
        if o.open_shot is None:
            o.open_shot = (ctx.ts, tuple(o.bbox), crop(view, o.bbox, w))
        ts, box, first = o.open_shot
        if (ctx.ts - ts).total_seconds() < STILL_S:
            return
        now_there = crop(view, box, w)
        if first is None or now_there is None or changed(first, now_there, STILL):
            o.open_shot = None                                 # шевелится: телефон в руке, а не на парте — смотрим дальше
            return
        was, cur = crop(o.before, o.bbox, w), crop(view, o.bbox, w)
        o.before = None
        if was is None or cur is None or o.bringer is None or not changed(was, cur, self.same_place):
            return
        o.appeared = True
        if o.owner is None:
            o.owner, o.owner_look = o.bringer

    def _step(self, o: _Obj, ctx: RuleContext, persons, by_id) -> list[Detection]:
        now = ctx.ts
        at_home = o.home is not None and _iou(o.bbox, o.home) >= 0.3
        if not o.known or at_home:
            o.vanish_suspect = None
        c, size = _center(o.bbox), _size(o.bbox)
        o.hist.append((now, c[0], c[1], size))
        while o.hist and (now - o.hist[0][0]).total_seconds() > self.static_s:
            o.hist.popleft()
        span = (now - o.hist[0][0]).total_seconds()
        moved = float(np.hypot(c[0] - o.hist[0][1], c[1] - o.hist[0][2]))
        moving = moved > self.static_move * size
        near = self._near(o, persons)
        near_ids = {t.track_id for t in near}
        for pid in list(o.near_since):
            if pid not in near_ids:
                del o.near_since[pid]
        for t in near:
            o.near_since.setdefault(t.track_id, now)
            o.last_near[t.track_id] = now
            o.seen_people[t.track_id] = t
        owner_near = o.owner is not None and o.owner in near_ids
        if owner_near:
            o.owner_near_at = now
        out: list[Detection] = []

        if o.known and o.home is not None and not at_home:     # вещь из сцены уехала с места — решаем отдельно
            return self._known_gone(o, ctx, persons, near, owner_near)
        if moving and not o.known:
            carrier = min(near, key=lambda t: _rect_dist(c, t.bbox), default=None)
            if (o.placed and o.brought and o.owner is not None and carrier is not None and not o.alerted_taken
                    and not owner_near and not self._same_person(o, carrier, ctx.image, now)):
                o.alerted_taken = True
                out.append(self._detection(TAKEN, o, ctx, [carrier], min(o.conf, carrier.conf), {}))
            # несут — новый эпизод; несущий — новый «владелец»
            o.static_since, o.placed, o.unattended_since, o.alerted_abandoned = None, False, None, False
            if carrier is not None:
                o.brought = True                                # его несут — значит, принесён, а не часть сцены
                if o.owner is None or not owner_near:
                    self._set_owner(o, carrier, ctx.image, now)      # кто несёт — тот теперь и «владелец»
            return out

        if span < 0.6 * self.static_s:                       # ещё не знаем, стоит ли
            return out
        o.static_since = o.static_since or now
        if not o.placed:
            o.placed, o.alerted_taken = True, False
            if near and (o.brought or self.known_s <= 0):      # кто рядом при постановке — владелец
                self._set_owner(o, min(near, key=lambda t: _rect_dist(c, t.bbox)), ctx.image, now)
            if o.owner is not None and o.owner in near_ids:
                o.owner_near_at = now
        if o.before is not None and not o.known:
            self._appeared(o, ctx, persons)
        if o.appeared or self.known_s > 0 and (now - o.static_since).total_seconds() >= self.known_s:
            o.known = True
        if o.known and not any(_overlap(o.bbox, t.bbox) for t in persons):
            o.home, o.patch = tuple(o.bbox), _patch(ctx.image, o.bbox)
        attended = owner_near
        if not attended:                                       # кто-то давно рядом — присматривает
            need = self.attend_s if o.brought or self.known_s <= 0 else self.known_owner_s
            for t in near:
                if (now - o.near_since[t.track_id]).total_seconds() >= need \
                        or self._same_person(o, t, ctx.image, now):
                    self._set_owner(o, t, ctx.image, now)
                    attended = True
                    break
        if attended:
            o.unattended_since = None
            return out
        o.unattended_since = o.unattended_since or now
        left_for = (now - o.unattended_since).total_seconds()
        if left_for >= self.abandon_s and not o.alerted_abandoned and o.brought:
            o.alerted_abandoned = True
            owner = by_id.get(o.owner) if o.owner is not None else None
            out.append(self._detection(ABANDONED, o, ctx, [owner] if owner else [], o.conf,
                                       {"unattended_s": round(left_for, 1)}))
        return out

    def _vanished(self, o: _Obj, ctx: RuleContext, persons, by_id) -> list[Detection]:
        now = ctx.ts
        gone = (now - o.last_seen).total_seconds()
        out: list[Detection] = []
        if o.known:
            return self._known_gone(o, ctx, persons, self._near(o, persons), False)
        if o.placed and o.brought and o.owner is not None and not o.alerted_taken:
            recent = [pid for pid, ts in o.last_near.items() if (o.last_seen - ts).total_seconds() <= 1.0]
            owner_recent = o.owner is not None and o.owner in recent
            if o.vanish_suspect is None:
                others = [by_id[p] for p in recent if p in by_id and p != o.owner]
                if others and not owner_recent:
                    c = _center(o.bbox)
                    o.vanish_suspect = (min(others, key=lambda t: _rect_dist(c, t.bbox)).track_id, now)
            elif gone >= self.confirm_s:
                pid = o.vanish_suspect[0]
                t = by_id.get(pid)
                if t is not None and t not in self._near(o, persons) and not self._same_person(o, t, ctx.image, now):
                    o.alerted_taken = True                     # исчез вместе с чужим, и тот ушёл
                    out.append(self._detection(TAKEN, o, ctx, [t], min(o.conf, t.conf), {}))
                o.vanish_suspect = None
        if gone > self.confirm_s + 0.5 and o.vanish_suspect is None:   # решение принято — в призраки
            del self.objs[o.obj_id]
            if o.placed and not o.alerted_taken:
                self.ghosts.append(o)
        return out

    # ---------- вещи из сцены (known_s > 0) ----------

    def _known_gone(self, o: _Obj, ctx: RuleContext, persons, near, owner_near: bool) -> list[Detection]:
        """Вещь из сцены сдвинулась или пропала. Ждём, пока её место откроется, и сверяем картинку."""
        now = ctx.ts
        for t in near:
            o.last_near[t.track_id] = now
            o.seen_people[t.track_id] = t
        if o.vanish_suspect is None:
            o.vanish_suspect = (None, now)
        since = o.vanish_suspect[1]
        if (now - since).total_seconds() < self.confirm_s:
            return []
        waited = (now - since).total_seconds() > self.ghost_s
        blocked = o.home is None or any(_overlap(o.home, t.bbox) for t in persons)
        if blocked and not waited:
            return []                                          # место заслонено — ещё не знаем
        self.objs.pop(o.obj_id, None)
        place = None if blocked else _patch(ctx.image, o.home)
        if place is None or o.patch is None or o.alerted_taken:
            return []
        if _similar(place, o.patch) >= self.same_place:        # вещь на месте, детектор её потерял
            o.known, o.vanish_suspect = False, None
            self.ghosts.append(o)
            return []
        # кто был рядом около пропажи; владелец среди них — значит, забрал сам (или при нём)
        recent = [pid for pid, ts in o.last_near.items() if (since - ts).total_seconds() <= 1.0]
        people = [o.seen_people[p] for p in recent if p in o.seen_people]
        if not people or any(self._same_person(o, t, ctx.image, now) for t in people):
            return []
        c = _center(o.home)
        t = min(people, key=lambda p: _rect_dist(c, p.bbox))
        o.alerted_taken, o.bbox = True, o.home
        return [self._detection(TAKEN, o, ctx, [t], min(o.conf, t.conf), {})]
