"""Драка: два уровня тревоги (ТЗ 6.1) — suspicion, затем confirmation с тем же episode_id.

Каждый кадр:
1. Кладём рамки и скелеты в окно window_s (~2 с).
2. Ищем группы из 2+ близких людей.
3. FightScorer даёт группе score 0..1 за окно (сейчас эвристика, потом модели).
4. Эпизод = группа, у которой score дошёл до suspect_thr:
   - первый раз            -> одно событие suspicion;
   - score >= confirm_thr подряд confirm_s секунд -> одно событие confirmation (тот же episode_id);
   - или, если задан confirm_scorer (ступень 2, M3): пока идёт эпизод, раз в confirm_every_s его оценка
     группы; confirm_hits раз подряд >= confirm_thr -> confirmation. Ступень 2 работает только на эпизодах;
   - или режим сканирования (scan_every_s > 0, M3 v2): раз в scan_every_s ступень 2 смотрит ещё и top
     scan_groups групп без открытого эпизода (по score ступени 1) — так ловятся драки, где ступень 1 молчит.
     Оценка >= confirm_thr у группы без эпизода -> новый эпизод: suspicion и (при confirm_hits 1) сразу
     confirmation; у подтверждённого эпизода — продлевает его (не шлёт повторов). scan_every_s 0 = как 1.0.0;
   - scan_pairs (25.12, FIGHT_SCAN_PAIRS.md): сканирование смотрит только группы из 2+ близких людей без открытого
     эпизода — одиночек и уже подтверждённые драки не проверяет. Пока камера молчит (repeat_s), не сканирует;
   - scan_full (M3 v3): при сканировании ступень 2 смотрит ещё и весь кадр — участники события = люди кадра
     (до 10); confirm_hits раз подряд >= confirm_thr -> confirmation. Людей в кадре нет — события нет (контракт);
   - confirm_hits > 1: пока ступень 2 даёт >= confirm_thr, эпизод не гаснет, даже если ступень 1 молчит;
   - suspect2_thr > 0 (V9, только со ступенью 2): эпизод заводится как обычно, но событие suspicion уходит, только
     когда оценка ступени 2 >= suspect2_thr (или сразу перед confirmation) — меньше пустых подозрений от одиночек
     и толпы; подтверждения от этого не меняются (жизнь эпизода та же). 0 — как 1.0.0: suspicion сразу;
   - score < suspect_thr дольше end_s или группа распалась -> эпизод закрыт;
   - merge_s > 0 (V9, 20.12): новый эпизод не позже merge_s после последней активности подтверждённого эпизода,
     с общим участником или с пересекающейся рамкой группы, — продолжение той же драки: тот же episode_id, уже
     подтверждён, событий не шлёт (одна драка — одна тревога: BE сводит драки по episode_id). Склеенные эпизоды окно
     не продлевают — иначе цепочка дотягивается до следующей драки тех же людей (FIGHT_V9.md). Первое подтверждение
     и его время не меняются. 0 — как раньше: каждый эпизод — свои suspicion и confirmation.
   - repeat_s > 0 (21.12): после подтверждения на камере repeat_s секунд любой новый эпизод на ней молчит — как
     склеенный с последней тревогой (тот же episode_id, без suspicion и confirmation), где бы он ни был в кадре.
     Отсчёт — от подтверждения, повторы его не продлевают: драка всё идёт — новая тревога раз в repeat_s. Нужно для
     демо-роликов по кругу (каждый круг — новые треки и новая «драка»); цена — вторая драка на той же камере в
     эти repeat_s тоже не придёт. Эпизод, открытый ещё до тревоги, с её приходом тоже замолкает (22.12): его
     suspicion мог уже уйти, confirmation не будет — такое подозрение закроет таймер BE. 0 — выключено.
   - suspect_repeat_s > 0 (26.12): после подозрения камера suspect_repeat_s секунд не шлёт новых подозрений, пока их не
     подтвердит ступень 2. Подтверждённая драка приходит сразу и в то же время, что и раньше: её suspicion уходит
     прямо перед confirmation. Отсчёт — от последнего отправленного подозрения, промолчавшие его не продлевают.
     Нужно, чтобы одно и то же ложное подозрение не приходило каждую минуту. 0 — как раньше.
   - partner_s > 0 (24.12): тревога по одиночке, а рядом partner_s секунд назад пропал из вида человек, чья рамка
     перекрывалась с его рамкой, — сцепились, один закрыл другого. Пропавший идёт в участники с последней своей
     рамкой: иначе его лицо не ищут. Не больше одного. Когда и какие тревоги приходят, от этого не меняется.
     Цена — вместо него может попасть прохожий, которого дерущийся заслонил. 0 — как раньше.
   Без подтверждения ML больше ничего не шлёт: 10-секундный таймер — задача BE.

Эпизод привязан к людям: группа на следующем кадре продолжает эпизод, если в ней
есть хотя бы один его участник.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from itertools import count

import cv2

from vision.analytics.fight_scorer import FrameObs, candidate_groups, make_scorer, score_groups
from vision.rules.base import Detection, Learn, Participant, Rule, RuleContext, register

SUSPICION, CONFIRMATION = "suspicion", "confirmation"
PARTNER_OVERLAP = 0.2      # partner_s: общая часть рамок, доля меньшей из двух


@dataclass
class _Episode:
    episode_id: str
    members: set[int]
    started: datetime
    last_active: datetime                 # последний момент со score >= suspect_thr
    confirm_since: datetime | None = None
    confirmed: bool = False
    last_score: float = 0.0
    last_check: datetime | None = None    # ступень 2: когда последний раз проверяли
    hits2: int = 0
    seen: set[int] = field(default_factory=set)
    announced: bool = True                # suspicion уже отправлен (False — ждём ступень 2, suspect2_thr)
    merged: bool = False                  # merge_s: продолжение подтверждённой драки (своих событий нет)


@dataclass
class _Confirmed:
    """Подтверждённая драка для склейки повторов (merge_s): кто, где и когда последний раз."""
    episode_id: str
    members: set[int]
    box: tuple[float, float, float, float]
    last: datetime


@dataclass
class _Seen:
    """Последний раз, когда человека было видно (partner_s): beside — чьи рамки тогда перекрывались с его."""
    ts: datetime
    box: tuple[float, float, float, float]
    conf: float
    beside: set[int]


def _group_box(group, boxes) -> tuple[float, float, float, float] | None:
    bx = [boxes[t] for t in group if t in boxes]
    if not bx:
        return None
    return (min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx))


def _overlap(a, b) -> bool:
    return a is not None and b is not None and a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _shared(a, b) -> float:
    """Общая часть двух рамок как доля меньшей из них."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h / small if w > 0 and h > 0 and small > 0 else 0.0


@register("fight")
class FightRule(Rule):
    incident_type = "fight"
    requires = {"persons", "poses"}

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        p = params
        self.window_s = float(p.get("window_s", 2.0))
        self.suspect_thr = float(p.get("suspect_thr", 0.5))
        self.confirm_thr = float(p.get("confirm_thr", 0.7))
        self.confirm_s = float(p.get("confirm_s", 1.0))
        self.end_s = float(p.get("end_s", 3.0))
        self.close_k = float(p.get("close_k", 1.0))
        self.solo = bool(p.get("solo", False))   # оценивать и одиночек (слившиеся рамки, лежащий не виден)
        self.scorer = make_scorer(p.get("scorer", "heuristic"), p.get("scorer_params"))
        self.confirm_scorer = (make_scorer(p["confirm_scorer"], p.get("confirm_scorer_params"))
                               if p.get("confirm_scorer") else None)
        self.confirm_every_s = float(p.get("confirm_every_s", 1.0))
        self.confirm_hits = int(p.get("confirm_hits", 1))
        self.suspect2_thr = float(p.get("suspect2_thr", 0.0))   # 0 — suspicion сразу (1.0.0)
        self.merge_s = float(p.get("merge_s", 0.0))              # 0 — каждый эпизод со своими событиями
        self._confirmed: dict[str, _Confirmed] = {}
        self.repeat_s = float(p.get("repeat_s", 0.0))            # 0 — тревога на каждую подтверждённую драку
        self.suspect_repeat_s = float(p.get("suspect_repeat_s", 0.0))   # 0 — каждое подозрение отправляется
        self._last_suspicion: datetime | None = None
        self._last_alarm: tuple[datetime, str] | None = None     # (когда, episode_id) последнего confirmation
        self._alarm_before = None                                # то же до него: on_held возвращает
        self.partner_s = float(p.get("partner_s", 0.0))          # 0 — участники только те, кто виден в миг тревоги
        self._seen: dict[int, _Seen] = {}
        self.scan_every_s = float(p.get("scan_every_s", 0.0))  # 0 — ступень 2 только на эпизодах (1.0.0)
        self.scan_groups = int(p.get("scan_groups", 2))         # сколько групп на камеру за один проход
        self.scan_pairs = bool(p.get("scan_pairs", False))       # только близкие люди без открытого эпизода
        self.scan_full = bool(p.get("scan_full", False))         # сканировать и весь кадр
        self.full_max_people = int(p.get("full_max_people", 10))
        self._last_scan: datetime | None = None
        self._full_hits = 0
        self.image_max = int(p.get("image_max", 640))   # кадры окна для видео-модели храним уменьшенными
        self.needs_images = self.scorer.needs_images or bool(self.confirm_scorer and self.confirm_scorer.needs_images)
        self._window: deque[FrameObs] = deque()
        self._episodes: list[_Episode] = []
        self._seq = count(1)

    def reset(self) -> None:
        self._window.clear()
        self._episodes.clear()
        self._confirmed.clear()
        self._seen.clear()
        # _last_alarm и _last_suspicion не сбрасываем: после переподключения камеры тревога не должна приходить заново
        self._last_scan = None
        self._full_hits = 0

    def on_held(self, dets: list[Detection], quiet: bool) -> None:
        """Подтверждение придержано: эпизод снова не подтверждён, ступень 2 проверит его ещё раз через confirm_every_s."""
        if quiet:
            self._last_alarm = self._alarm_before
        held = {d.episode_id for d in dets}
        for e in self._episodes:
            if e.episode_id in held and not e.merged:
                e.confirmed, e.hits2, e.confirm_since = False, 0, None
        for i in held:
            self._confirmed.pop(i, None)

    def phase_of(self, track_id: int) -> str | None:
        """Для отрисовки: suspicion / confirmation, если человек в активном эпизоде.

        Эпизод, с которым ступень 2 ещё не согласилась, не показываем: события по нему тоже нет. Молчащий
        повтор (merge_s, repeat_s) ступень 2 не проверяла — это только подозрение."""
        for e in self._episodes:
            if track_id in e.members and e.announced:
                return CONFIRMATION if e.confirmed and not e.merged else SUSPICION
        return None

    def update(self, ctx: RuleContext) -> list[Detection]:
        now = ctx.ts
        boxes = {t.track_id: t.bbox for t in ctx.tracks}
        confs = {t.track_id: t.conf for t in ctx.tracks}
        if self.partner_s > 0:
            self._notice(boxes, confs, now)
        image, scale = None, 1.0
        if self.needs_images and ctx.image is not None:
            h, w = ctx.image.shape[:2]
            scale = min(1.0, self.image_max / max(h, w))
            image = ctx.image if scale == 1.0 else cv2.resize(ctx.image, (round(w * scale), round(h * scale)),
                                                              interpolation=cv2.INTER_AREA)
        self._window.append(FrameObs(now, boxes, dict(ctx.poses or {}), image, scale))
        while self._window and (now - self._window[0].ts).total_seconds() > self.window_s:
            self._window.popleft()

        out: list[Detection] = []
        window = list(self._window)
        scores: list[tuple[float, list[int]]] = []
        groups = candidate_groups(boxes, self.close_k, self.solo)
        for group, score in zip(groups, score_groups(self.scorer, window, groups, self.window_s)):  # ступень 1 пачкой
            scores.append((score, group))
            ep = self._episode_for(group)
            if ep is None:
                if score < self.suspect_thr:
                    continue
                ep = self._merged(group, boxes, now)                # повтор подтверждённой драки — без событий
                if ep is None:
                    ep = _Episode(self._new_id(now), set(group), now, now)
                    if (self.suspect2_thr > 0 and self.confirm_scorer is not None) or self._hushed(now):
                        ep.announced = False                 # suspicion — когда ступень 2 согласится
                    else:
                        out.append(self._event(SUSPICION, ep, group, score, ctx, confs))
                self._episodes.append(ep)
            ep.members |= set(group)
            ep.last_score = score
            if score >= self.suspect_thr:
                ep.last_active = now
            if not ep.confirmed and self._quiet(now):     # открылся до тревоги другого эпизода — тоже молчит
                ep.confirmed = ep.merged = True
            if ep.confirmed:
                continue
            if self.confirm_scorer is not None:           # ступень 2: своя оценка, только на эпизоде
                if ep.last_check is None or (now - ep.last_check).total_seconds() >= self.confirm_every_s:
                    ep.last_check = now
                    s2 = self.confirm_scorer.score(window, group, self.window_s)
                    if not ep.announced and (s2 >= self.confirm_thr or (
                            s2 >= self.suspect2_thr and not self._hushed(now))):
                        ep.announced = True                  # suspicion всегда раньше confirmation
                        out.append(self._event(SUSPICION, ep, group, score, ctx, confs))
                    ep.hits2 = ep.hits2 + 1 if s2 >= self.confirm_thr else 0
                    if 0 < ep.hits2 < self.confirm_hits:   # ждём следующего окна: M3 держит эпизод открытым
                        ep.last_active = now
                    if ep.hits2 >= self.confirm_hits:
                        ep.confirmed = True
                        out.append(self._event(CONFIRMATION, ep, group, s2, ctx, confs))
                continue
            if score >= self.confirm_thr:
                ep.confirm_since = ep.confirm_since or now
                if (now - ep.confirm_since).total_seconds() >= self.confirm_s:
                    ep.confirmed = True
                    if not ep.announced:                     # промолчавшее подозрение (suspect_repeat_s)
                        ep.announced = True
                        out.append(self._event(SUSPICION, ep, group, score, ctx, confs))
                    out.append(self._event(CONFIRMATION, ep, group, score, ctx, confs))
            else:
                ep.confirm_since = None

        if self.scan_every_s > 0 and self.confirm_scorer is not None and boxes and not (
                self.scan_pairs and self._quiet(now)) and (
                self._last_scan is None or (now - self._last_scan).total_seconds() >= self.scan_every_s):
            self._last_scan = now
            out += self._scan(scores, window, now, ctx, confs)
            if self.scan_full:
                out += self._scan_full(window, now, ctx, confs)

        if self.merge_s > 0:
            self._remember_confirmed(boxes, now)
        # закрываем эпизоды, где давно спокойно или людей уже нет
        self._episodes = [e for e in self._episodes
                          if (now - e.last_active).total_seconds() <= self.end_s
                          and e.members & boxes.keys()]
        return out

    def _scan(self, scores, window, now, ctx: RuleContext, confs) -> list[Detection]:
        """Ступень 2 на top scan_groups групп по score ступени 1 (кроме неподтверждённых эпизодов — их
        проверяет ступень 2 эпизода)."""
        out: list[Detection] = []
        if self.scan_pairs:
            todo = [(s, g) for s, g in scores if len(g) > 1 and self._episode_for(g) is None]
        else:
            todo = [(s, g) for s, g in scores if not ((ep := self._episode_for(g)) and not ep.confirmed)]
        for _, group in sorted(todo, key=lambda x: -x[0])[:self.scan_groups]:
            s2 = self.confirm_scorer.score(window, group, self.window_s)
            if s2 < self.confirm_thr:
                continue
            ep = self._episode_for(group)
            if ep is not None:                              # уже подтверждён: держим открытым, без повторов
                ep.members |= set(group)
                ep.last_active = now
                continue
            if (ep := self._merged(group, window[-1].boxes if window else {}, now)) is not None:
                ep.last_check = now                         # повтор подтверждённой драки — без событий
                self._episodes.append(ep)
                continue
            ep = _Episode(self._new_id(now), set(group), now, now, last_check=now, hits2=1)
            self._episodes.append(ep)
            out.append(self._event(SUSPICION, ep, group, s2, ctx, confs))
            if ep.hits2 >= self.confirm_hits:
                ep.confirmed = True
                out.append(self._event(CONFIRMATION, ep, group, s2, ctx, confs))
        return out

    def _scan_full(self, window, now, ctx: RuleContext, confs) -> list[Detection]:
        """Ступень 2 по всему кадру. Участники — люди кадра (самые уверенные), эпизод — общий с их группами."""
        s2 = self.confirm_scorer.score_full(window)
        self._full_hits = self._full_hits + 1 if s2 >= self.confirm_thr else 0
        if not self._full_hits:
            return []
        group = sorted(confs, key=lambda t: -confs[t])[:self.full_max_people]
        out: list[Detection] = []
        ep = self._episode_for(group)
        if ep is None:
            ep = _Episode(self._new_id(now), set(group), now, now, last_check=now)
            self._episodes.append(ep)
            out.append(self._event(SUSPICION, ep, group, s2, ctx, confs))
        ep.last_active = now
        if not ep.confirmed and self._full_hits >= self.confirm_hits:
            ep.confirmed = True
            out.append(self._event(CONFIRMATION, ep, sorted(ep.members & set(group)) or group, s2, ctx, confs))
        return out

    def _quiet(self, now: datetime) -> bool:
        """repeat_s: на камере недавно была тревога."""
        return bool(self.repeat_s > 0 and self._last_alarm
                    and (now - self._last_alarm[0]).total_seconds() <= self.repeat_s)

    def _hushed(self, now: datetime) -> bool:
        """suspect_repeat_s: на камере недавно уже было подозрение."""
        return bool(self.suspect_repeat_s > 0 and self._last_suspicion
                    and (now - self._last_suspicion).total_seconds() <= self.suspect_repeat_s)

    def _merged(self, group: list[int], boxes: dict, now: datetime) -> _Episode | None:
        """merge_s: новый эпизод — продолжение недавней подтверждённой драки (общий участник или рамки групп
        пересекаются)? -> эпизод с её episode_id, уже подтверждённый. Иначе None.
        repeat_s: недавно была тревога на камере — любой новый эпизод молчит так же."""
        if self._quiet(now):
            return _Episode(self._last_alarm[1], set(group), now, now, confirmed=True, merged=True)
        if self.merge_s <= 0:
            return None
        gb, g = _group_box(group, boxes), set(group)
        hits = [c for c in self._confirmed.values()
                if (now - c.last).total_seconds() <= self.merge_s and (c.members & g or _overlap(c.box, gb))]
        if not hits:
            return None
        c = max(hits, key=lambda c: c.last)
        return _Episode(c.episode_id, g, now, now, confirmed=True, merged=True)

    def _remember_confirmed(self, boxes: dict, now: datetime) -> None:
        """Подтверждённые эпизоды -> память для merge_s: участники и рамка видимых участников (и от склеенных),
        последняя активность — только у эпизода, который сам подтвердился."""
        for e in self._episodes:
            if not e.confirmed:
                continue
            box = _group_box(e.members, boxes)
            c = self._confirmed.get(e.episode_id)
            if c is None:
                if box is not None and not e.merged:      # память устарела — повтор её не воскрешает
                    self._confirmed[e.episode_id] = _Confirmed(e.episode_id, set(e.members), box, e.last_active)
                continue
            c.members |= e.members
            c.box = box or c.box
            if not e.merged:                              # окно — от активности подтверждённого эпизода
                c.last = max(c.last, e.last_active)
        self._confirmed = {k: c for k, c in self._confirmed.items()
                           if (now - c.last).total_seconds() <= self.merge_s}

    def _notice(self, boxes: dict, confs: dict, now: datetime) -> None:
        for tid, box in boxes.items():
            beside = {o for o, b in boxes.items() if o != tid and _shared(box, b) >= PARTNER_OVERLAP}
            self._seen[tid] = _Seen(now, box, confs[tid], beside)
        self._seen = {t: s for t, s in self._seen.items() if (now - s.ts).total_seconds() <= self.partner_s}

    def _hidden_partner(self, group, boxes: dict) -> int | None:
        """partner_s: кого закрыл собой одиночка. Он и пропавший были в кадре одновременно, значит, это разные люди,
        а не один человек, которому трекер сменил номер."""
        if len(group) != 1 or group[0] not in boxes:
            return None
        me = group[0]
        gone = [t for t, s in self._seen.items()
                if t not in boxes and me in s.beside and _shared(s.box, boxes[me]) >= PARTNER_OVERLAP]
        return max(gone, key=lambda t: self._seen[t].ts, default=None)

    def _episode_for(self, group: list[int]) -> _Episode | None:
        for e in self._episodes:
            if e.members & set(group):
                return e
        return None

    def _new_id(self, now: datetime) -> str:
        return f"{self.camera_id}:{now:%Y%m%dT%H%M%S}:{next(self._seq)}"

    def _event(self, kind: str, ep: _Episode, group, score, ctx: RuleContext, confs) -> Detection:
        tracks = {t.track_id: t for t in ctx.tracks}
        learn = None
        if kind == SUSPICION:
            self._last_suspicion = ctx.ts
        if kind == CONFIRMATION:
            if self._last_alarm is None or self._last_alarm[0] != ctx.ts:
                self._alarm_before = self._last_alarm
            self._last_alarm = (ctx.ts, ep.episode_id)
            x = getattr(self.confirm_scorer, "last_features", None)      # только что считала эту группу
            learn = None if x is None else Learn(self.confirm_scorer.space, x)
        people = [Participant(tid, ctx.norm_bbox(tracks[tid].bbox), round(confs[tid], 3))
                  for tid in group if tid in tracks]
        hidden = self._hidden_partner(group, {i: t.bbox for i, t in tracks.items()})
        if hidden is not None:
            s = self._seen[hidden]
            people.append(Participant(hidden, ctx.norm_bbox(s.box), round(s.conf, 3)))
        return Detection(
            incident_type=self.incident_type, event_type=kind, camera_id=self.camera_id,
            occurred_at=ctx.ts, confidence=round(float(score), 3), participants=people,
            episode_id=ep.episode_id, learn=learn,
        )
