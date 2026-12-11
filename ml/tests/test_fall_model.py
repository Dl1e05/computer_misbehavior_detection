"""M4: правило fall_model — признаки окна и машина состояний (вероятности модели подставляем сами), без GPU."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.rules import RULES, RuleContext
from vision.rules.fall_model import FEAT, STEPS, FallModelRule, flip_x, window_features

FPS = 8
T0 = datetime(2026, 12, 7, 12, 0, tzinfo=timezone.utc)
BOX = (100.0, 100.0, 160.0, 280.0)


def kp(cx=130.0, cy=190.0):
    k = np.zeros((17, 3), np.float32)
    k[:, 0], k[:, 1], k[:, 2] = cx, cy, 0.9
    return k


class Scripted(FallModelRule):
    """Вероятности [обычное, падает, на полу] по кадрам из списка — вместо модели."""

    def __init__(self, script, **params):
        super().__init__("cam-test", params)
        self.script, self.i = script, 0

    def probs(self, ctx, x):
        p = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return np.asarray([p] * len(ctx.tracks), np.float32)


def run(rule, n, move=lambda i: 0.0):
    out = []
    for i in range(n):
        dx = move(i)
        box = (BOX[0] + dx, BOX[1], BOX[2] + dx, BOX[3])
        ctx = RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, [Track(1, box, 0.9, 0)],
                          poses={1: kp(130 + dx)})
        out += rule.update(ctx)
    return out


OTHER, FALLING, GROUND = (0.9, 0.05, 0.05), (0.02, 0.95, 0.03), (0.05, 0.05, 0.9)


def test_registered():
    assert RULES["fall_model"] is FallModelRule


def test_fall_then_still_gives_one_event():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 60
    ev = run(Scripted(script, fall_thr=0.9, still_s=2.0), len(script))
    assert len(ev) == 1 and ev[0].incident_type == "fall"
    assert (ev[0].occurred_at - T0).total_seconds() == pytest.approx((8 + 2.0 * FPS) / FPS, abs=0.2)


def test_lying_down_without_fall_no_event():
    script = [OTHER] * 8 + [GROUND] * 60                  # лёг сам: «на полу» без «падает»
    assert run(Scripted(script, fall_thr=0.9, still_s=2.0), len(script)) == []


def test_fall_and_get_up_no_event():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 4 + [OTHER] * 40
    assert run(Scripted(script, fall_thr=0.9, still_s=2.0, get_up_s=0.5), len(script)) == []


def test_moving_on_ground_waits():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 60
    moving = lambda i: 30.0 * (i % 2) if i < 40 else 0.0     # шевелится до 5 с, потом замер  # noqa: E731
    ev = run(Scripted(script, fall_thr=0.9, still_s=2.0, still_motion=0.05), len(script), moving)
    assert len(ev) == 1 and (ev[0].occurred_at - T0).total_seconds() >= 40 / FPS + 2.0 - 0.2


def test_window_features_shape_and_reference():
    s = [(i / FPS, BOX, kp()) for i in range(16)]
    x = window_features(s, 15 / FPS)
    assert x.shape == (STEPS, FEAT) and x.dtype == np.float32
    assert x[:, 0].all() and x[:, 1].all()
    assert np.allclose(x[:, 2:4], 0) and np.allclose(x[:, 5], 1.0)      # центр совпадает с опорой, h/h = 1


def test_window_features_missing_frames():
    s = [(i / FPS, BOX, None) for i in range(0, 16, 4)]                # трек виден редко, скелета нет
    x = window_features(s, 15 / FPS)
    assert 0 < x[:, 0].sum() < STEPS and x[:, 1].sum() == 0


def test_window_features_scale_invariant():
    s1 = [(i / FPS, BOX, kp()) for i in range(16)]
    big = tuple(v * 2 for v in BOX)
    s2 = [(i / FPS, big, kp(260.0, 380.0)) for i in range(16)]
    assert np.allclose(window_features(s1, 15 / FPS), window_features(s2, 15 / FPS), atol=1e-5)


def test_flip_twice_is_identity():
    x = np.random.default_rng(0).normal(size=(3, STEPS, FEAT)).astype(np.float32)
    assert np.allclose(flip_x(flip_x(x)), x)


def test_no_weights_raises_on_update():
    rule = FallModelRule("cam-test", {})
    with pytest.raises(RuntimeError):
        rule.update(RuleContext("cam-test", T0, 640, 480, [Track(1, BOX, 0.9, 0)], poses={1: kp()}))
