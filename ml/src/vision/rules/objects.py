"""Оставленный предмет и «забрал другой» (ТЗ 18, шаг 11, пакет B).

Логика — analytics/objects.py (ObjectWatcher): предметы, владельцы, присмотр, исчезновение.
Два правила — два типа событий (каждое можно включить на камере отдельно):
- abandoned_object: предмет стоит без присмотра abandon_s; участник — владелец, если он ещё в кадре
  (может быть пусто: владелец ушёл); bbox — рамка предмета; details: object_class, unattended_s.
- object_taken: поставленный предмет унёс не владелец, пока владельца рядом не было; участник — кто унёс;
  bbox — рамка предмета; details: object_class. Инцидент на проверку, не доказательство кражи.
- property_taken («унесли с места», analytics/places.py): имущество в зоне (монитор, клавиатура, ноутбук) пропало со
  своего места после визита человека. Наружу — тот же тип object_taken: для BE это один вид сигнала.
  whole_frame: true — следим за всем кадром, зоны не нужны и не учитываются (их рисуют для «входа в зону»).
Камеру закрыли, засветили или повернули — все три правила ждут (rules/scene_guard.py): вещи не «украли», их не видно.
guard: false — без этой проверки; guard: {settle_s, give_up_s, ...} — свои пороги.
Лиц нет ни для одного из них (решение BE 25.11): эти типы не в FACE_EVENTS.
Детектор ищет предметы только на камерах, где включено одно из этих правил (requires: objects).
"""
from __future__ import annotations

from vision.analytics.objects import ABANDONED, TAKEN, ObjectWatcher
from vision.analytics.places import PlaceWatcher
from vision.analytics.zones import Zone, new_geometry_id
from vision.rules.base import Detection, Participant, Rule, RuleContext, register
from vision.rules.scene_guard import OK, PAUSE, RELEARN, RESUME, SceneGuard


def _apart(a, b) -> float:
    """Расстояние между центрами рамок в ростах человека."""
    dx, dy = (a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2
    return (dx * dx + dy * dy) ** 0.5 / max(a[3] - a[1], b[3] - b[1], 1e-6)


class _GuardedRule(Rule):
    """Общее: есть ли на кадре поиск предметов и можно ли верить картинке."""
    requires = {"persons", "objects", "image"}

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        g = params.get("guard", True)
        self.guard = SceneGuard(camera_id, g if isinstance(g, dict) else None) if g is not False else None

    def reset(self) -> None:
        self.watcher.reset()
        if self.guard is not None:
            self.guard.reset()

    def _can_judge(self, ctx: RuleContext) -> bool:
        if ctx.objects is None:                               # предметы на этом кадре не искали — это не «вещь пропала»
            return False
        state = self.guard.check(ctx) if self.guard is not None else OK
        if state == RESUME:
            self.watcher.resume(ctx.ts)
        elif state == RELEARN:
            self.watcher.reset()
        return state != PAUSE


class _ObjectRule(_GuardedRule):
    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        self.watcher = ObjectWatcher(camera_id, params)

    def update(self, ctx: RuleContext) -> list[Detection]:
        if not self._can_judge(ctx):
            return []
        return [d for d in self.watcher.update(ctx) if d.incident_type == self.incident_type]

    def state_of(self, obj_id: int) -> str | None:
        """Для отрисовки: что с предметом сейчас."""
        o = self.watcher.objs.get(obj_id)
        if o is None:
            return None
        if o.alerted_abandoned:
            return "ABANDONED"
        if o.unattended_since is not None:
            return "unattended"
        return "owner" if o.owner is not None else ("static" if o.placed else "moving")


@register("abandoned_object")
class AbandonedObjectRule(_ObjectRule):
    incident_type = ABANDONED


@register("object_taken")
class ObjectTakenRule(_ObjectRule):
    incident_type = TAKEN
    SHOW_S = 10.0                                  # столько секунд после события кража подписана в эфире; на события не влияет
    LOST_S = 2.0                                   # трекер потерял вора: столько ждём его под новым номером (только подпись)

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        self.repeat_s = float(params.get("repeat_s", 0.0))      # после тревоги камера столько молчит; 0 — не молчит
        self._last_alarm = self._alarm_before = None
        self._shown: list[Detection] = []
        self._takers: dict[int, tuple] = {}                     # номер вора -> (последняя рамка, когда видели)
        self._known_ids: set[int] = set()

    def reset(self) -> None:
        super().reset()
        self._shown, self._takers, self._known_ids = [], {}, set()

    def update(self, ctx: RuleContext) -> list[Detection]:
        self._shown = [d for d in self._shown if 0 <= (ctx.ts - d.occurred_at).total_seconds() <= self.SHOW_S]
        found = super().update(ctx)
        self._shown += found
        self._follow(ctx, found)
        if found and self.repeat_s > 0:
            if self._last_alarm is not None and (ctx.ts - self._last_alarm).total_seconds() <= self.repeat_s:
                return []
            self._alarm_before, self._last_alarm = self._last_alarm, ctx.ts
        return found

    def on_held(self, dets: list[Detection], quiet: bool) -> None:
        if quiet and self.repeat_s > 0:
            self._last_alarm = self._alarm_before

    def _follow(self, ctx: RuleContext, found: list[Detection]) -> None:
        """Подпись в эфире переходит на новый номер, если трекер потерял вора и тут же нашёл его рядом."""
        if not self._shown:
            self._takers = {}
        now = {t.track_id: t.bbox for t in ctx.tracks}
        for p in (p for d in found for p in d.participants):
            x1, y1, x2, y2 = p.bbox
            self._takers[p.track_id] = ((x1 * ctx.frame_w, y1 * ctx.frame_h, x2 * ctx.frame_w, y2 * ctx.frame_h), ctx.ts)
        for tid, (box, seen) in list(self._takers.items()):
            if tid in now:
                self._takers[tid] = (now[tid], ctx.ts)
                continue
            gone = (ctx.ts - seen).total_seconds()
            fresh = [(_apart(box, b), i) for i, b in now.items() if i not in self._known_ids]
            if gone > self.LOST_S:
                del self._takers[tid]
            elif fresh and min(fresh)[0] <= 0.5 + gone:            # в ростах: человек проходит около роста в секунду
                del self._takers[tid]
                self._takers[min(fresh)[1]] = (now[min(fresh)[1]], ctx.ts)
        self._known_ids = set(now) | set(self._takers)

    def phase_of(self, track_id: int) -> str | None:
        """Для эфира: этот человек только что унёс чужую вещь."""
        return "taken" if track_id in self._takers else None

    def places(self) -> list[tuple]:
        """Для эфира: где лежала унесённая вещь — рамки в долях кадра."""
        return [d.bbox for d in self._shown]


@register("property_taken")
class PropertyTakenRule(_GuardedRule):
    incident_type = TAKEN
    uses_zones = True

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        self.whole_frame = bool(params.get("whole_frame", False))
        if self.whole_frame:
            whole = Zone(new_geometry_id(camera_id, "whole-frame"), camera_id, [(0, 0), (1, 0), (1, 1), (0, 1)])
            self.zones = {whole.zone_id: whole}
        else:
            self.zones = {z.zone_id: z for z in params.get("zones", []) if z.active and z.camera_id == camera_id}
        self.watcher = PlaceWatcher(params)

    def set_zones(self, zones: list) -> None:
        if not self.whole_frame:
            super().set_zones(zones)

    def update(self, ctx: RuleContext) -> list[Detection]:
        if not self._can_judge(ctx):
            return []
        out = []
        for g in self.watcher.update(list(self.zones.values()), ctx):
            t = g.person
            out.append(Detection(
                incident_type=TAKEN, event_type="detection", camera_id=self.camera_id, occurred_at=ctx.ts,
                confidence=round(float(min(g.item.conf, t.conf)), 3),
                participants=[Participant(t.track_id, ctx.norm_bbox(t.bbox), round(t.conf, 3))],
                bbox=tuple(round(v, 4) for v in ctx.norm_bbox(g.item.bbox)), extra={"object_class": g.item.cls_name}))
        return out
