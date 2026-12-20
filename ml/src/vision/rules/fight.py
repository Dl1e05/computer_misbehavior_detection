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
   - scan_full (M3 v3): при сканировании ступень 2 смотрит ещё и весь кадр — участники события = люди кадра
     (до 10); confirm_hits раз подряд >= confirm_thr -> confirmation. Людей в кадре нет — события нет (контракт);
   - confirm_hits > 1: пока ступень 2 даёт >= confirm_thr, эпизод не гаснет, даже если ступень 1 молчит;
   - suspect2_thr > 0 (V9, только со ступенью 2): эпизод заводится как обычно, но событие suspicion уходит, только
     когда оценка ступени 2 >= suspect2_thr (или сразу перед confirmation) — меньше пустых подозрений от одиночек
     и толпы; подтверждения от этого не меняются (жизнь эпизода та же). 0 — как 1.0.0: suspicion сразу;
   - score < suspect_thr дольше end_s или группа распалась -> эпизод закрыт.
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

from vision.analytics.fight_scorer import FrameObs, candidate_groups, make_scorer
from vision.rules.base import Detection, Participant, Rule, RuleContext, register

SUSPICION, CONFIRMATION = "suspicion", "confirmation"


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
        self.scan_every_s = float(p.get("scan_every_s", 0.0))  # 0 — ступень 2 только на эпизодах (1.0.0)
        self.scan_groups = int(p.get("scan_groups", 2))         # сколько групп на камеру за один проход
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
        self._last_scan = None
        self._full_hits = 0

    def phase_of(self, track_id: int) -> str | None:
        """Для отрисовки: suspicion / confirmation, если человек в активном эпизоде."""
        for e in self._episodes:
            if track_id in e.members:
                return CONFIRMATION if e.confirmed else SUSPICION
        return None

    def update(self, ctx: RuleContext) -> list[Detection]:
        now = ctx.ts
        boxes = {t.track_id: t.bbox for t in ctx.tracks}
        confs = {t.track_id: t.conf for t in ctx.tracks}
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
        for group in candidate_groups(boxes, self.close_k, self.solo):
            score = self.scorer.score(window, group, self.window_s)
            scores.append((score, group))
            ep = self._episode_for(group)
            if ep is None:
                if score < self.suspect_thr:
                    continue
                ep = _Episode(self._new_id(now), set(group), now, now)
                self._episodes.append(ep)
                if self.suspect2_thr > 0 and self.confirm_scorer is not None:
                    ep.announced = False                     # suspicion — когда ступень 2 согласится
                else:
                    out.append(self._event(SUSPICION, ep, group, score, ctx, confs))
            ep.members |= set(group)
            ep.last_score = score
            if score >= self.suspect_thr:
                ep.last_active = now
            if ep.confirmed:
                continue
            if self.confirm_scorer is not None:           # ступень 2: своя оценка, только на эпизоде
                if ep.last_check is None or (now - ep.last_check).total_seconds() >= self.confirm_every_s:
                    ep.last_check = now
                    s2 = self.confirm_scorer.score(window, group, self.window_s)
                    if not ep.announced and (s2 >= self.suspect2_thr or s2 >= self.confirm_thr):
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
                    out.append(self._event(CONFIRMATION, ep, group, score, ctx, confs))
            else:
                ep.confirm_since = None

        if self.scan_every_s > 0 and self.confirm_scorer is not None and boxes and (
                self._last_scan is None or (now - self._last_scan).total_seconds() >= self.scan_every_s):
            self._last_scan = now
            out += self._scan(scores, window, now, ctx, confs)
            if self.scan_full:
                out += self._scan_full(window, now, ctx, confs)

        # закрываем эпизоды, где давно спокойно или людей уже нет
        self._episodes = [e for e in self._episodes
                          if (now - e.last_active).total_seconds() <= self.end_s
                          and e.members & boxes.keys()]
        return out

    def _scan(self, scores, window, now, ctx: RuleContext, confs) -> list[Detection]:
        """Ступень 2 на top scan_groups групп по score ступени 1 (кроме неподтверждённых эпизодов — их
        проверяет ступень 2 эпизода)."""
        out: list[Detection] = []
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

    def _episode_for(self, group: list[int]) -> _Episode | None:
        for e in self._episodes:
            if e.members & set(group):
                return e
        return None

    def _new_id(self, now: datetime) -> str:
        return f"{self.camera_id}:{now:%Y%m%dT%H%M%S}:{next(self._seq)}"

    def _event(self, kind: str, ep: _Episode, group, score, ctx: RuleContext, confs) -> Detection:
        tracks = {t.track_id: t for t in ctx.tracks}
        return Detection(
            incident_type=self.incident_type, event_type=kind, camera_id=self.camera_id,
            occurred_at=ctx.ts, confidence=round(float(score), 3),
            participants=[Participant(tid, ctx.norm_bbox(tracks[tid].bbox), round(confs[tid], 3))
                          for tid in group if tid in tracks],
            episode_id=ep.episode_id,
        )
