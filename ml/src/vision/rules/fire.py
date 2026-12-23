"""Огонь: событие, только если пламя видно на нескольких прогонах подряд в одном месте.

- Модель огня гоняется не каждый кадр, а run_hz раз в секунду (решает конвейер);
  правило получает ctx.fire только на кадрах, где модель запускалась (иначе None).
- Временной фильтр (ТЗ): пламя найдено в >= min_hits из последних window_runs прогонов
  примерно в одном месте (старт: 4 из 5).
- Одно событие на очаг: повтор — только если в этом месте огня не было clear_s секунд.
- per_place (19.12): очаги считаются по отдельности. Раньше (false) горящий очаг — или лампа, принятая
  за огонь, — закрывал всю камеру: второй пожар в том же кадре события не давал.
- repeat_s (19.12): очаг горит дольше repeat_s — напоминаем новым событием (0 — не напоминать). Иначе после
  ошибочной «Ложной тревоги» система молчит, пока огонь не погаснет.
- Опция flicker (ТЗ 6.3, блики): настоящее пламя «дрожит» — меняются размер рамки и
  яркость; статичная лампа — нет. Включать по результатам тестов.
- Опция person_mask (02.12, FIRE_V7.md): рамка огня/дыма, которая почти целиком лежит на человеке
  (доля её площади внутри рамки трека человека >= person_ioa), не считается — красная/оранжевая одежда.
  Большой очаг, который выходит за человека, остаётся. Цена: зажигалку или факел в руке тоже не увидим.
- participants пустой, вместо них bbox очага (контракт шага 8).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime

import cv2
import numpy as np

from vision.rules.base import Detection, Rule, RuleContext, register


@dataclass
class _Run:
    ts: datetime
    boxes: list[tuple[float, float, float, float, float]]   # x1, y1, x2, y2 (доли 0–1), conf
    brightness: list[float]                                  # средняя яркость в рамке, 0–1


@dataclass
class _Focus:
    """Очаг, о котором уже сообщили."""
    box: tuple[float, float, float, float]
    last_seen: datetime
    reported: datetime


def _iou(a, b) -> float:
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def ioa(a, b) -> float:
    """Доля площади рамки a, лежащая внутри рамки b."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / area if area > 0 else 0.0


def same_place(a, b, iou_min: float = 0.1, center_k: float = 0.5) -> bool:
    """Рамки примерно в одном месте: пересекаются или центры близко (доля размера рамки)."""
    if _iou(a, b) >= iou_min:
        return True
    ca = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2)
    cb = ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    size = max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return abs(ca[0] - cb[0]) <= center_k * size and abs(ca[1] - cb[1]) <= center_k * size


@register("fire")
class FireRule(Rule):
    incident_type = "fire"
    requires = {"fire"}

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, params)
        p = params
        self.window_runs = int(p.get("window_runs", 5))
        self.min_hits = int(p.get("min_hits", 4))
        self.clear_s = float(p.get("clear_s", 10.0))
        self.classes = set(p.get("classes", ["fire"]))        # дым — отдельное правило smoke (свой тип события)
        self.min_conf = float(p.get("min_conf", 0.25))
        self.flicker = bool(p.get("flicker", False))
        self.flicker_min = float(p.get("flicker_min", 0.05))  # мин. разброс размера/яркости
        self.person_mask = bool(p.get("person_mask", False))  # не считать рамки, лежащие на человеке
        self.person_ioa = float(p.get("person_ioa", 0.5))
        self.per_place = bool(p.get("per_place", False))
        self.focus_k = float(p.get("focus_k", 2.0))           # языки пламени рядом — тот же очаг (в размерах рамки)
        self.repeat_s = float(p.get("repeat_s", 0.0))
        self._runs: deque[_Run] = deque(maxlen=self.window_runs)
        self._foci: list[_Focus] = []

    def reset(self) -> None:
        self._runs.clear()
        self._foci = []

    def update(self, ctx: RuleContext) -> list[Detection]:
        if ctx.fire is None:                       # на этом кадре модель огня не запускалась
            return []
        names = getattr(ctx, "fire_names", None) or {0: "smoke", 1: "fire"}
        boxes, bright = [], []
        gray = cv2.cvtColor(ctx.image, cv2.COLOR_BGR2GRAY) if self.flicker and ctx.image is not None else None
        for x1, y1, x2, y2, conf, cls in np.asarray(ctx.fire).reshape(-1, 6):
            if conf < self.min_conf or names.get(int(cls), str(int(cls))) not in self.classes:
                continue
            if self.on_person((x1, y1, x2, y2), ctx.tracks):
                continue                           # огонь «на человеке» — одежда, не очаг
            nb = ctx.norm_bbox((x1, y1, x2, y2))
            boxes.append((*nb, float(conf)))
            if gray is not None:
                crop = gray[int(y1):int(y2) + 1, int(x1):int(x2) + 1]
                bright.append(float(crop.mean()) / 255 if crop.size else 0.0)
        self._runs.append(_Run(ctx.ts, boxes, bright))
        self._foci = [f for f in self._foci if (ctx.ts - f.last_seen).total_seconds() < self.clear_s]
        fresh = []                                 # рамки, о которых ещё не сообщали
        for b in boxes:
            near = [f for f in self._foci if self._same_focus(b, f)]
            for f in near:
                f.last_seen = ctx.ts
                if self.per_place:
                    f.box = b[:4]                  # пламя растёт и смещается — следуем за ним
            if not near:
                fresh.append(b)
        due = [f for f in self._foci if self.repeat_s and f.last_seen == ctx.ts
               and (ctx.ts - f.reported).total_seconds() >= self.repeat_s]
        if due:                                    # всё ещё горит — напоминание
            fresh = fresh or [b for b in boxes if not self.per_place or any(self._same_focus(b, f) for f in due)]
        if not fresh:
            return []

        ref = max(fresh, key=lambda b: b[4])       # самая уверенная рамка — кандидат в очаг
        matched = []                               # (box, brightness)
        for run in self._runs:
            for i, b in enumerate(run.boxes):
                if same_place(ref[:4], b[:4]):
                    matched.append((b, run.brightness[i] if i < len(run.brightness) else None))
                    break
        if len(matched) < self.min_hits:
            return []
        if self.flicker and not self._flickers(matched):
            return []

        known = [f for f in self._foci if self._same_focus(ref, f)]
        for f in known:
            f.reported = ctx.ts
        if not known:
            self._foci.append(_Focus(ref[:4], ctx.ts, ctx.ts))
        conf = float(np.mean([b[4] for b, _ in matched]))
        return [Detection(
            incident_type=self.incident_type, event_type="detection", camera_id=self.camera_id,
            occurred_at=ctx.ts, confidence=round(conf, 3), participants=[],
            bbox=tuple(round(v, 4) for v in ref[:4]),
        )]

    def on_person(self, box, tracks) -> bool:
        """Рамка лежит на человеке, правило её не считает (person_mask)."""
        return self.person_mask and any(ioa(box, t.bbox) >= self.person_ioa for t in tracks or [])

    def confirmed(self, box) -> bool:
        """Для отрисовки: об очаге в этом месте (доли кадра) уже сообщили, и он ещё не считается потухшим."""
        return any(self._same_focus(box, f) for f in self._foci)

    def _same_focus(self, box, focus: _Focus) -> bool:
        return not self.per_place or same_place(box[:4], focus.box, center_k=self.focus_k)

    def _flickers(self, matched) -> bool:
        """Пламя меняет размер и/или яркость между прогонами; лампа/экран — почти нет."""
        areas = np.array([(b[2] - b[0]) * (b[3] - b[1]) for b, _ in matched])
        area_var = float(areas.std() / areas.mean()) if areas.mean() > 0 else 0.0
        br = np.array([v for _, v in matched if v is not None])
        bright_var = float(br.std()) if br.size >= 2 else 0.0
        return max(area_var, bright_var) >= self.flicker_min


@register("smoke")
class SmokeRule(FireRule):
    """Дым — отдельный тип события (решение BE 25.11, тот же дисклеймер, что у огня).
    Та же модель и тот же фильтр M из N, только класс smoke. Важность у BE — критично."""
    incident_type = "smoke"

    def __init__(self, camera_id: str, params: dict):
        super().__init__(camera_id, {**params, "classes": params.get("classes", ["smoke"])})
