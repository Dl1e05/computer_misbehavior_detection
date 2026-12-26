"""Камеру закрыли, повернули или засветили — вещи при этом не «украли». Синтетика без детектора."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.rules import RULES, RuleContext

FPS, W, H = 4, 960, 540
T0 = datetime(2026, 12, 25, 9, 0, tzinfo=timezone.utc)
NAMES = {0: "bag", 1: "laptop", 2: "phone", 3: "monitor", 4: "keyboard"}
RNG = np.random.default_rng(5)
ROOM = cv2.resize(RNG.integers(40, 220, (18, 32, 3), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
THING = cv2.resize(RNG.integers(0, 255, (6, 8, 3), np.uint8), (100, 70), interpolation=cv2.INTER_NEAREST)
AT = (430, 260)
OWNER, STRANGER = (1, (200, 40, 40)), (7, (40, 40, 200))       # трек, цвет одежды
SHIFT = (W // 3, H // 4)


def covered(im):
    return np.full_like(im, 28)


def glare(im):
    return np.full_like(im, 255)


def moved(im):
    return np.roll(im, (SHIFT[1], SHIFT[0]), (0, 1))


class Scene:
    def __init__(self, name, **params):
        self.rule, self.i, self.events, self.tid = RULES[name]("cam", params), 0, [], 1

    def step(self, seconds, at=AT, persons=(), camera=None, seen=True):
        for _ in range(round(seconds * FPS)):
            im, objs, tracks = ROOM.copy(), [], []
            dx, dy = SHIFT if camera is moved else (0, 0)
            if at:
                x, y = at
                im[y:y + 70, x:x + 100] = THING
                if seen and camera in (None, moved):
                    objs = [Track(self.tid, (x + dx, y + dy, x + dx + 100, y + dy + 70), 0.6, 1)]
            for (pid, color), px in persons:
                im[150:500, px - 50:px + 50] = color
                if camera in (None, moved):
                    tracks.append(Track(pid, (px - 50 + dx, 150 + dy, px + 50 + dx, 500 + dy), 0.9, 0))
            im = camera(im) if camera else im
            self.events += self.rule.update(RuleContext("cam", T0 + timedelta(seconds=self.i / FPS), W, H, tracks,
                                                        image=im, objects=objs, object_names=NAMES))
            self.i += 1
        return self


def known(**kw):                                                # ноутбук стоит на столе, при нас его не приносили
    return Scene("object_taken", classes=["laptop"], known_s=5, known_owner_s=20, confirm_s=2, same_look=0.2, **kw).step(12)


def brought(**kw):                                              # хозяин принёс, поставил и ушёл
    s = Scene("object_taken", classes=["laptop"], confirm_s=2, same_look=0.2, **kw).step(6, at=None)
    for x in range(230, AT[0] + 1, 25):
        s.step(0.25, at=(x, AT[1]), persons=[(OWNER, x + 50)])
    return s.step(4, persons=[(OWNER, AT[0] + 50)]).step(4)


def place(**kw):
    return Scene("property_taken", classes=["laptop"], learn_s=8, gone_s=3, whole_frame=True, **kw).step(12)


def kinds(s):
    return [e.incident_type for e in s.events]


@pytest.mark.parametrize("start", [known, brought, place])
@pytest.mark.parametrize("camera", [covered, glare, moved])
def test_camera_trouble_is_not_a_theft(start, camera):
    s = start().step(1, persons=[(STRANGER, 480)])
    s.step(8, persons=[(STRANGER, 480)], camera=camera)
    s.tid = 2                                                   # трекер за это время сменил вещи номер
    s.step(3, persons=[(STRANGER, 480)]).step(12, persons=[(STRANGER, 60)]).step(5)
    assert s.events == []


@pytest.mark.parametrize("start", [known, brought, place])
def test_theft_is_still_found_after_camera_trouble(start):
    s = start().step(6, camera=covered).step(8)
    s.step(1.5, persons=[(STRANGER, 480)]).step(1, at=None, persons=[(STRANGER, 480)])
    s.step(4, at=None, persons=[(STRANGER, 900)]).step(6, at=None)
    assert kinds(s) == ["object_taken"] and s.events[0].participants[0].track_id == 7


def test_camera_left_turned_things_are_learned_again():
    s = known(guard={"give_up_s": 20})
    s.step(60, camera=moved)                                    # так и оставили: новый вид — норма
    s.step(1.5, persons=[(STRANGER, 480)], camera=moved).step(1, at=None, persons=[(STRANGER, 480)], camera=moved)
    s.step(8, at=None, persons=[(STRANGER, 150)], camera=moved)
    assert kinds(s) == ["object_taken"]


def test_owner_of_brought_thing_is_remembered_through_camera_trouble():
    s = brought().step(5, camera=covered)
    s.tid = 2
    s.step(4).step(1.5, persons=[(OWNER, 480)]).step(1, at=None, persons=[(OWNER, 480)])
    assert s.step(8, at=None, persons=[(OWNER, 800)]).events == []


def test_bag_that_only_paused_before_the_trouble_is_forgotten():
    s = Scene("object_taken", classes=["laptop"], confirm_s=2, same_look=0.2).step(6, at=None)
    for x in range(230, AT[0] + 1, 25):
        s.step(0.25, at=(x, AT[1]), persons=[(OWNER, x + 50)])
    s.step(2.5, persons=[(OWNER, AT[0] + 50)]).step(10, camera=covered)      # замер на 2.5 с, камеру закрыли, ушёл
    s.tid = 2
    s.step(3, persons=[(STRANGER, 480)])                                    # на том же месте другой со своей вещью
    for x in range(AT[0], 800, 25):
        s.step(0.25, at=(x, AT[1]), persons=[(STRANGER, x + 50)])
    assert s.events == []


def test_guard_can_be_switched_off():
    s = known(guard=False)
    assert s.rule.guard is None


def test_whole_frame_ignores_drawn_zones():
    r = RULES["property_taken"]("cam", {"whole_frame": True, "zones": []})
    before = r.zones
    r.set_zones([])                                             # администратор меняет зоны для «входа в зону»
    assert r.zones is before and next(iter(before.values())).contains(0.99, 0.01)
