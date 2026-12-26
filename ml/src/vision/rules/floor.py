"""«Лежит на полу» — часть правила fall_model для коридоров, лестниц и холлов (FALL_FLOOR.md). По умолчанию выключено.

В коридоре лежать негде, поэтому упал человек или лёг — не важно. fall_model на каждом кадре говорит, лежит ли человек
(P(на полу) и лежачая поза); здесь только время, скамейки и «одна тревога на человека»:

  лежит after_s и не меньше share кадров -> событие lying_motionless; не лежит up_s подряд — встал, отсчёт заново;
  номер трека сменился на том же месте — отсчёт продолжается;
  на скамейке (почти целиком внутри и выше ножек) — ждём bench_after_s: спящий на скамейке не тревога, но забывать о нём нельзя.

Параметры в cameras.yaml: fall_model -> floor: {after_s: 5}. Скамейки: benches: false — не искать; bench_zones — свои
рамки [x1, y1, x2, y2] в долях кадра; bench_finder — параметры BenchFinder. as_fall: true — слать как «падение» (fall):
решение пользователя 25.12 для коридоров, тип lying_motionless BE пока не принимает; версия в событии — fall_floor.
Лица таких участников не снимаем (Detection.faces): согласие на лица дано для падения, а не для «лежит».
Пауза после тревоги (repeat_s) — общая с падением.
"""
from __future__ import annotations

from dataclasses import dataclass

from vision.analytics.benches import BenchFinder, BenchMemory, covered
from vision.inference.pose import iou

INCIDENT = "lying_motionless"


def on_bench(person, bench, inside: float = 0.7) -> bool:
    """Лежит НА скамейке: рамка почти вся внутри и заканчивается выше ножек. Упал перед скамейкой — нет."""
    return covered(person, bench) >= inside and person[3] <= bench[3] - 0.1 * (bench[3] - bench[1])


@dataclass
class _Lie:
    since: float
    last_ok: float
    last: float
    box: tuple
    n: int = 0
    ok: int = 0
    done: bool = False


class FloorWatch:
    def __init__(self, params: dict, finder=None):
        p = params
        self.after_s, self.share, self.up_s = float(p.get("after_s", 5.0)), float(p.get("share", 0.7)), float(p.get("up_s", 1.0))
        self.bench_after_s = float(p.get("bench_after_s", 600.0))
        self.carry_s = float(p.get("carry_s", 3.0))
        self.as_fall = bool(p.get("as_fall", False))
        self.zones = [tuple(map(float, z)) for z in p.get("bench_zones") or []]
        if finder is None and p.get("benches", True):
            finder = BenchFinder(**(p.get("bench_finder") or {}))
        self.memory = BenchMemory(finder, **(p.get("bench_memory") or {}))
        self.lies: dict[int, _Lie] = {}

    def reset(self) -> None:
        self.lies.clear()
        self.memory.restart()

    def benches(self, w: int, h: int) -> list[tuple]:
        return [(z[0] * w, z[1] * h, z[2] * w, z[3] * h) for z in self.zones] + self.memory.benches()

    def forget(self, tid: int) -> None:
        self.lies.pop(tid, None)

    def told(self, tid: int) -> None:
        """Об этом человеке уже сообщили как о падении."""
        if tid in self.lies:
            self.lies[tid].done = True

    def step(self, now: float, people: list[tuple], w: int, h: int) -> list:
        """people: [(трек, лежит ли на этом кадре)] -> треки, о которых пора сообщить."""
        out, benches = [], self.benches(w, h)
        live = {t.track_id for t, _ in people}
        for t, lying in people:
            s = self.lies.get(t.track_id)
            if s is None:
                if not lying:
                    continue
                s = self.lies[t.track_id] = self._carry(t, now, live) or _Lie(now, now, now, t.bbox)
            s.n, s.ok, s.last = s.n + 1, s.ok + int(lying), now
            if lying:
                s.last_ok, s.box = now, tuple(t.bbox)
            elif now - s.last_ok >= self.up_s:
                del self.lies[t.track_id]            # встал
                continue
            if s.done or not lying or now - s.since < self.after_s or s.ok < self.share * s.n:
                continue
            if now - s.since < self.bench_after_s and any(on_bench(t.bbox, b) for b in benches):
                continue
            s.done = True
            out.append(t)
        for tid in [k for k, s in self.lies.items() if now - s.last > max(self.carry_s, 10.0)]:
            del self.lies[tid]
        return out

    def _carry(self, t, now: float, live: set) -> _Lie | None:
        """Новый номер там, где только что лежал пропавший, — тот же человек."""
        for tid, s in self.lies.items():
            if tid not in live and now - s.last <= self.carry_s and iou(s.box, t.bbox) >= 0.4:
                return self.lies.pop(tid)
        return None
