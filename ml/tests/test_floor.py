"""«Лежит на полу» и скамейки (FALL_FLOOR.md): без видео, весов и видеокарты."""
from datetime import datetime, timedelta, timezone

import numpy as np

from vision.analytics.benches import BenchMemory
from vision.analytics.tracker import Track
from vision.events.schema import is_agreed
from vision.rules.base import RuleContext
from vision.rules.fall_model import FallModelRule
from vision.rules.floor import FloorWatch, on_bench

T0, FPS = datetime(2026, 1, 1, tzinfo=timezone.utc), 8
LIE, STAND = (300, 600, 600, 700), (400, 400, 480, 700)
BENCH = (250, 500, 700, 800)


def tr(box=LIE, tid=1):
    return Track(tid, box, 0.9, 0)


def watch(frames, finder=None, **p):
    """frames: список [(трек, лежит)] -> [(секунда, id)]."""
    w = FloorWatch({"after_s": 5, "benches": False, **p}, finder)
    return [(i / FPS, t.track_id) for i, f in enumerate(frames) for t in w.step(i / FPS, f, 1920, 1080)]


def test_lying_alarms_once_after_delay():
    ev = watch([[(tr(), True)]] * (60 * FPS))
    assert ev == [(5.0, 1)]


def test_short_lying_and_standing_give_nothing():
    assert watch([[(tr(), True)]] * (4 * FPS) + [[(tr(STAND), False)]] * (3 * FPS) + [[(tr(), True)]] * (4 * FPS)) == []
    assert watch([[(tr(STAND), False)]] * (60 * FPS)) == []


def test_blinking_answer_still_counts_but_rare_one_does_not():
    assert len(watch([[(tr(), i % 5 != 0)] for i in range(20 * FPS)])) == 1       # 80% кадров
    assert watch([[(tr(), i % 2 == 0)] for i in range(20 * FPS)]) == []           # 50%


def test_new_id_on_same_place_continues():
    ev = watch([[(tr(), True)]] * (3 * FPS) + [[]] * FPS + [[(tr(tid=7), True)]] * (3 * FPS))
    assert ev and ev[0][1] == 7 and ev[0][0] <= 5.2


def test_bench_waits_and_floor_in_front_does_not():
    on, front = (300, 520, 650, 640), (300, 700, 650, 830)
    zone = [[BENCH[0] / 1920, BENCH[1] / 1080, BENCH[2] / 1920, BENCH[3] / 1080]]
    assert on_bench(on, BENCH) and not on_bench(front, BENCH)
    assert watch([[(tr(on), True)]] * (30 * FPS), bench_zones=zone) == []
    assert watch([[(tr(on), True)]] * (61 * FPS), bench_zones=zone, bench_after_s=60) == [(60.0, 1)]
    assert len(watch([[(tr(front), True)]] * (10 * FPS), bench_zones=zone)) == 1


def look(mem, shots, people=(), t0=0.0):
    for i, boxes in enumerate(shots):
        mem.finder = lambda image, b=boxes: list(b)
        mem.next_t = -1e9
        mem.look(t0 + i, np.zeros((2, 2, 3)), people)


def test_bench_needs_many_looks_and_survives_people():
    mem = BenchMemory(finder=lambda im: [])
    look(mem, [[BENCH]])
    assert mem.benches() == []                                      # один раз — ещё не скамейка
    look(mem, [[(252, 503, 698, 797)]] * 3)
    assert len(mem.benches()) == 1
    look(mem, [[]] * 20, people=[(260, 480, 680, 790)])             # закрыта людьми
    assert len(mem.benches()) == 1
    look(mem, [[]] * 12)                                            # унесли
    assert mem.benches() == []


def test_single_mistake_never_becomes_bench():
    mem = BenchMemory(finder=lambda im: [])
    look(mem, [[BENCH], [], [], [], [], [BENCH], [], [], []])
    assert mem.benches() == []


def test_bench_search_is_rare_and_failure_is_not_fatal():
    calls = []

    def finder(im):
        calls.append(1)
        return [BENCH]
    mem = BenchMemory(finder, warm_s=20, warm_n=10, recheck_s=900)
    for s in range(3600):
        mem.look(float(s), np.zeros((2, 2, 3)), [])
    assert len(calls) <= 16

    def broken(im):
        raise RuntimeError("нет весов")
    mem = BenchMemory(broken)
    mem.look(0.0, np.zeros((2, 2, 3)), [])
    assert mem.benches() == [] and mem.next_t >= 900


class Rule(FallModelRule):
    """P модели задаём по кадрам."""
    def set(self, ps):
        self.ps, self.k = ps, -1
        return self

    def probs(self, ctx, x):
        self.k += 1
        return np.asarray([self.ps[self.k]] * len(ctx.tracks), np.float32).reshape(-1, 3)


P = {"stand": (1, 0, 0), "fall": (0.1, 0.9, 0), "lie": (0.05, 0.05, 0.9)}


def run(names, boxes, **params):
    rule = Rule("cam", {"fall_thr": 0.6, "ground_thr": 0.7, "still_s": 2, "down_s": 4, **params}).set([P[n] for n in names])
    out = []
    for i, b in enumerate(boxes):
        ctx = RuleContext("cam", T0 + timedelta(seconds=i / FPS), 1920, 1080, [tr(b)], poses={})
        out += [(d.incident_type, i / FPS) for d in rule.update(ctx)]
    return out


def test_rule_is_off_by_default_and_reports_unseen_fall_when_on():
    names, boxes = ["lie"] * (10 * FPS), [LIE] * (10 * FPS)
    assert run(names, boxes) == []
    ev = run(names, boxes, floor={"after_s": 5, "benches": False})
    assert [e[0] for e in ev] == ["lying_motionless"]
    assert not is_agreed("lying_motionless")                        # BE тип не принимает: в брокер не уйдёт


def test_as_fall_is_sent_without_faces_and_with_own_version():
    rule = Rule("cam", {"fall_thr": 0.6, "ground_thr": 0.7, "repeat_s": 300, "floor": {"after_s": 5, "benches": False, "as_fall": True}})
    rule.set([P["lie"]] * (10 * FPS) + [P["stand"]] * (5 * FPS) + [P["lie"]] * (10 * FPS))
    got = []
    for i in range(25 * FPS):
        box = STAND if 10 * FPS <= i < 15 * FPS else LIE
        got += rule.update(RuleContext("cam", T0 + timedelta(seconds=i / FPS), 1920, 1080, [tr(box)], poses={}))
    assert [(d.incident_type, d.faces, d.version_of) for d in got] == [("fall", False, "fall_floor")]     # второе — в паузе repeat_s


def test_seen_fall_gives_one_alarm_not_two():
    names = ["stand"] * FPS + ["fall"] * 4 + ["lie"] * (30 * FPS)
    boxes = [STAND] * FPS + [LIE] * (4 + 30 * FPS)
    ev = run(names, boxes, floor={"after_s": 5, "benches": False})
    assert [e[0] for e in ev] == ["fall"]
    assert run(names, boxes) == ev
