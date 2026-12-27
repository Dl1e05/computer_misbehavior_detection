"""camera_tampering 0.2.0: сравнение по блокам (сдвиг, поворот, частично закрыли) и «выключили свет» — не саботаж."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import cv2
import numpy as np
import pytest

from vision.rules import RULES, RuleContext
from vision.rules.tampering import block_ncc

T0 = datetime(2026, 12, 19, 12, 0, tzinfo=timezone.utc)
W, H = 640, 360
RNG = np.random.default_rng(3)
SCENE = cv2.resize(RNG.integers(40, 220, (12, 20, 3), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
NEW = {"min_lost": 0.5, "dark_ok": True}


def run(after, before_s=8, after_s=8, **params):
    r, ev = RULES["camera_tampering"]("cam", params), []
    for i in range((before_s + after_s) * 2):
        t = i / 2
        im = SCENE if t < before_s else after(SCENE)
        ev += r.update(RuleContext("cam", T0 + timedelta(seconds=t), W, H, [], image=im))
    return [e.extra["tamper_type"] for e in ev]


def rotate(im, deg=8):
    return cv2.warpAffine(im, cv2.getRotationMatrix2D((W / 2, H / 2), deg, 1.1), (W, H), borderMode=cv2.BORDER_REFLECT)


def people(im):                                                # толпа закрыла 40% кадра
    out = im.copy()
    for x in range(0, W, 160):
        out[60:, x:x + 64] = (30, 30, 160)
    return out


def lights_off(im):
    return np.clip(im * 0.1 + RNG.normal(0, 2, im.shape) + 3, 0, 255).astype(np.uint8)


def hand(im):
    return cv2.resize(RNG.integers(0, 40, (2, 3, 3), np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)


def test_small_turn_is_found_only_by_blocks():
    assert run(rotate, moved_corr=0.0) == []
    assert run(rotate, moved_corr=0.0, **NEW) == ["moved"]


def test_lights_off_is_not_tampering_but_hand_is():
    assert run(lights_off) == ["covered"]                      # 0.1.0: тревога каждый вечер
    assert run(lights_off, **NEW) == []
    assert run(hand, **NEW) == ["covered"]


@pytest.mark.parametrize("change", [people, lambda im: np.clip(im * 1.3 + 10, 0, 255).astype(np.uint8)])
def test_crowd_and_brighter_light_are_normal(change):
    assert run(change, **NEW) == []


def test_empty_wall_has_nothing_to_compare():
    assert block_ncc(np.full((90, 160), 128, np.float32), np.zeros((90, 160), np.float32)).size == 0


def test_blocks_ignore_brightness():
    g = cv2.cvtColor(cv2.resize(SCENE, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
    assert block_ncc(g, 0.5 * g + 20).min() > 0.99
