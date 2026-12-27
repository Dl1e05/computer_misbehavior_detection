"""«Унесли с места» (property_taken): имущество в зоне пропало после визита человека. Синтетика без детектора."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import cv2
import numpy as np

from vision.analytics.tracker import Track
from vision.analytics.zones import Zone
from vision.events.builder import event_from_detection
from vision.rules import RULES, RuleContext, build_rules

FPS, W, H = 4, 1000, 800
T0 = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
NAMES = {0: "bag", 1: "laptop", 2: "phone", 3: "monitor", 4: "keyboard"}
ZONE = Zone("7b0f9a52-5a7c-4b0e-9c53-0d6f2f9f0a01", "cam", [(0.2, 0.3), (0.8, 0.3), (0.8, 0.8), (0.2, 0.8)])
RNG = np.random.default_rng(0)
ROOM = cv2.GaussianBlur(RNG.integers(60, 200, (H, W, 3), np.uint8), (31, 31), 0)
ROOM = cv2.normalize(ROOM, None, 60, 200, cv2.NORM_MINMAX)
LAPTOP = cv2.resize(RNG.integers(0, 255, (6, 8, 3), np.uint8), (100, 70), interpolation=cv2.INTER_NEAREST)
AT, ELSEWHERE = (450, 420), (620, 420)


class Room:
    def __init__(self, zone=ZONE, **params):
        p = {"learn_s": 10, "gone_s": 3, "classes": ["laptop", "monitor"], "zones": [zone], **params}
        self.rule, self.i, self.events, self.light = RULES["property_taken"]("cam", p), 0, [], 1.0

    def step(self, seconds, at=AT, persons=(), seen=True, cls=1, searched=True):
        for _ in range(round(seconds * FPS)):
            img = ROOM.copy()
            objs = []
            if at:
                x, y = at
                img[y:y + 70, x:x + 100] = LAPTOP
                if seen:
                    objs = [Track(1, (x, y, x + 100, y + 70), 0.6, cls)]
            tracks = []
            for pid, px in persons:
                box = (px - 60, 200, px + 60, 700)
                img[box[1]:box[3], box[0]:box[2]] = (40, 40, 200)
                tracks.append(Track(pid, box, 0.9, 0))
            img = np.clip(img * self.light, 0, 255).astype(np.uint8)
            self.events += self.rule.update(RuleContext(
                "cam", T0 + timedelta(seconds=self.i / FPS), W, H, tracks, image=img,
                objects=objs if searched else None, object_names=NAMES))
            self.i += 1
        return self


def visit_and_take(r: Room):
    r.step(15).step(1, persons=[(7, 300)]).step(2, persons=[(7, 500)])      # подошёл, заслонил
    return r.step(1, at=None, persons=[(7, 500)]).step(1, at=None, persons=[(7, 250)]).step(8, at=None)


def test_taken_after_visit_one_event_with_the_taker():
    r = visit_and_take(Room())
    assert [e.incident_type for e in r.events] == ["object_taken"]
    e = event_from_detection(r.events[0], "ml-node-1-20261219T000000Z-ab12", "m")       # проходит контракт 1.1
    assert e.participants[0].track_id == 7 and e.details.object_class == "laptop"
    assert e.bbox == (0.45, 0.525, 0.55, 0.6125)


def test_detector_blinks_but_thing_is_there():
    assert Room().step(15).step(40, seen=False, persons=[(7, 250)]).events == []


def test_person_stands_in_front_for_a_long_time():
    r = Room().step(15).step(60, seen=False, persons=[(7, 500)]).step(10)
    assert r.events == []


def test_put_back_before_gone_s():
    r = Room().step(15).step(2, persons=[(7, 500)]).step(2, at=None, persons=[(7, 250)]).step(1, persons=[(7, 500)]).step(10)
    assert r.events == []


def test_moved_inside_zone_is_not_taken():
    r = Room().step(15).step(2, persons=[(7, 500)]).step(20, at=ELSEWHERE, persons=[(7, 250)])
    assert r.events == []


def test_thing_that_was_there_only_briefly_is_not_property():
    r = Room().step(5).step(2, persons=[(7, 500)]).step(20, at=None)           # студент положил ноутбук и забрал
    assert r.events == []


def test_nobody_near_no_event():
    assert Room().step(15).step(30, at=None).events == []


def test_light_change_is_not_theft():
    r = Room().step(15, persons=[(7, 250)])
    r.light = 0.4
    assert r.step(20, seen=False, persons=[(7, 250)]).events == []


def test_passer_by_after_the_theft_is_not_blamed():
    r = Room().step(15).step(1, persons=[(7, 500)]).step(0.5, at=None, persons=[(7, 500)])
    r.step(0.5, at=None, persons=[(7, 200)]).step(1, at=None, persons=[(9, 620)]).step(8, at=None)
    assert [e.participants[0].track_id for e in r.events] == [7]


def test_schedule_and_other_camera():
    closed = Zone(ZONE.zone_id, "cam", ZONE.polygon, schedule=[{"days": "mon", "from": "00:00", "to": "00:01"}], tz="UTC")
    assert visit_and_take(Room(zone=closed)).events == []                         # 19.12.2026 — суббота
    assert not build_rules("other", {"property_taken": {"zones": None}}, {ZONE.zone_id: ZONE})[0].zones


def test_frames_without_object_search_are_skipped():
    r = Room().step(15).step(20, at=None, persons=[(7, 500)], searched=False)
    assert r.events == []


def other(x, y, since_box=(100, 70), tid=5, cls=1):
    return Track(tid, (x, y, x + since_box[0], y + since_box[1]), 0.6, cls)


def feed(r: Room, seconds, objs, persons=(), draw=True):
    """Кадры с произвольным набором предметов; draw — нарисован ли ноутбук на своём месте."""
    for _ in range(round(seconds * FPS)):
        img = ROOM.copy()
        if draw:
            img[AT[1]:AT[1] + 70, AT[0]:AT[0] + 100] = LAPTOP
        tracks = [Track(pid, (px - 60, 200, px + 60, 700), 0.9, 0) for pid, px in persons]
        for t in tracks:
            x1, y1, x2, y2 = t.bbox
            img[y1:y2, x1:x2] = (40, 40, 200)
        r.events += r.rule.update(RuleContext("cam", T0 + timedelta(seconds=r.i / FPS), W, H, tracks, image=img,
                                              objects=objs, object_names=NAMES))
        r.i += 1
    return r


def test_same_kind_of_thing_next_to_it_does_not_hide_the_theft():
    home, neighbour = other(*AT, tid=1), other(250, 600, tid=2)              # второй ноутбук стоял тут всегда
    r = feed(Room(), 15, [home, neighbour])
    feed(r, 2, [neighbour], persons=[(7, 500)], draw=False)
    feed(r, 10, [neighbour], draw=False)
    assert len(r.events) == 1


def test_bigger_thing_put_nearby_is_not_our_thing_moved():
    r = feed(Room(), 15, [other(*AT, tid=1)])
    feed(r, 2, [], persons=[(7, 500)], draw=False)
    feed(r, 10, [other(220, 380, (260, 200), tid=3)], draw=False)            # втрое больше — другая вещь
    assert len(r.events) == 1


def test_thing_hidden_for_long_while_learning_is_not_forgotten():
    r = feed(Room(forget_s=3), 6, [other(*AT, tid=1)])                       # ещё не выучили (learn_s 10)
    feed(r, 8, [], persons=[(7, 500)])                                        # 8 с заслоняют
    feed(r, 3, [other(*AT, tid=1)])
    feed(r, 1, [], persons=[(7, 500)], draw=False)
    feed(r, 8, [], draw=False)
    assert len(r.events) == 1


def test_owner_rules_skip_frames_without_object_search():
    for name in ("object_taken", "abandoned_object"):
        rule = RULES[name]("cam", {"classes": ["laptop"], "known_s": 5, "confirm_s": 1})
        for i in range(30 * FPS):
            searched = i < 8 * FPS or i % 2 == 0
            ctx = RuleContext("cam", T0 + timedelta(seconds=i / FPS), W, H, [], image=ROOM,
                              objects=[other(*AT, tid=1)] if searched else None, object_names=NAMES)
            assert rule.update(ctx) == []
        assert 1 in rule.watcher.objs                                         # вещь не «пропадала»
