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


# ---------------- FALL_V5: «не встал» вместо «замер», пропавший лежащий ----------------

def test_moving_on_ground_fires_by_not_up():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 60
    moving = lambda i: 30.0 * (i % 2)                       # шевелится всё время  # noqa: E731
    ev = run(Scripted(script, fall_thr=0.9, still_s=2.0, down_s=3.0), len(script), moving)
    assert len(ev) == 1 and (ev[0].occurred_at - T0).total_seconds() == pytest.approx(1 + 3.0, abs=0.2)
    assert run(Scripted(script, fall_thr=0.9, still_s=2.0), len(script), moving) == []      # v3: события нет


def test_get_up_before_down_s_no_event():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 14 + [OTHER] * 40
    moving = lambda i: 30.0 * (i % 2)  # noqa: E731
    assert run(Scripted(script, fall_thr=0.9, down_s=3.0), len(script), moving) == []


def run_vanish(rule, seen, total):
    out = []
    for i in range(total):
        tr = [Track(1, BOX, 0.9, 0)] if i < seen else []
        out += rule.update(RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, tr, poses={1: kp()}))
    return out


def test_fallen_and_vanished():
    script = [OTHER] * 8 + [FALLING] * 4 + [GROUND]
    ev = run_vanish(Scripted(script, fall_thr=0.9, vanish_s=4.0), 12, 80)
    assert len(ev) == 1 and (ev[0].occurred_at - T0).total_seconds() == pytest.approx(5.0, abs=0.2)
    assert ev[0].confidence == pytest.approx(0.7 * 0.9, abs=0.01)
    assert run_vanish(Scripted(script, fall_thr=0.9), 12, 80) == []


def test_walked_away_is_not_vanished():
    script = [OTHER] * 8 + [FALLING] * 2 + [OTHER] * 2       # последний вид — стоит
    assert run_vanish(Scripted(script, fall_thr=0.9, vanish_s=4.0), 12, 80) == []


def test_repair_keeps_lost_lying_person():
    from vision.rules.fall_track import TrackRepair
    script = [OTHER] * 8 + [FALLING] * 4 + [GROUND] * 60
    rule = Scripted(script, fall_thr=0.9, still_s=2.0)
    rule.repair = TrackRepair(lambda im, box: [(BOX, 0.8, kp())], find_dt=0.0)
    rule.probs = lambda ctx, x: np.asarray([script[min(rule.i, 71)]] * len(ctx.tracks), np.float32)
    out = []
    for i in range(60):
        rule.i = i
        tr = [Track(1, BOX, 0.9, 0)] if i < 12 else []
        out += rule.update(RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, tr, poses={},
                                       image=np.zeros((480, 640, 3), np.uint8)))
    assert len(out) == 1 and out[0].participants[0].track_id == 1


def run_tracks(rule, frames):
    """frames: [[(id, рамка), ...], ...] — кадры с частотой FPS."""
    out = []
    for i, fr in enumerate(frames):
        tr = [Track(t, b, 0.9, 0) for t, b in fr]
        out += rule.update(RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, tr, poses={}))
    return out


SWAP = dict(fall_thr=0.9, still_s=2.0)
SWAP_SCRIPT = [OTHER] * 8 + [FALLING] * 3 + [GROUND]


def test_jump_to_far_person_is_not_fall():
    a, b = (100.0, 100.0, 160.0, 280.0), (300.0, 160.0, 400.0, 280.0)      # за кадр ушёл на рост с лишним
    frames = [[(1, a)]] * 8 + [[(1, b)]] * 40
    assert len(run_tracks(Scripted(SWAP_SCRIPT, **SWAP), frames)) == 1       # без защиты — ложное
    assert run_tracks(Scripted(SWAP_SCRIPT, swap_guard=True, **SWAP), frames) == []


def test_place_taken_by_other_track_is_not_fall():
    a, b = (100.0, 100.0, 160.0, 280.0), (140.0, 180.0, 240.0, 290.0)
    frames = [[(1, a)]] * 8 + [[(1, b), (2, a)]] * 40
    ids = lambda **kw: [p.track_id for e in run_tracks(Scripted(SWAP_SCRIPT, **SWAP, **kw), frames)  # noqa: E731
                        for p in e.participants]
    assert 1 in ids() and 1 not in ids(swap_guard=True)      # сценарий «падает» общий для обоих, смотрим только трек 1


def test_swap_guard_keeps_real_fall_next_to_person():
    """Обычное падение (рамка оседает за несколько кадров), рядом стоит другой — событие остаётся."""
    other = (200.0, 100.0, 260.0, 280.0)
    fall = [(100.0 - 10 * k, 100.0 + 30 * k, 160.0 + 10 * k, 280.0) for k in range(1, 5)]
    frames = ([[(1, (100.0, 100.0, 160.0, 280.0)), (2, other)]] * 8 + [[(1, b), (2, other)] for b in fall]
              + [[(1, fall[-1]), (2, other)]] * 40)
    got = run_tracks(Scripted(SWAP_SCRIPT, swap_guard=True, **SWAP), frames)
    assert 1 in [p.track_id for e in got for p in e.participants]


def test_ensemble_in_one_batch_equals_nets_one_by_one():
    import torch
    from vision.rules.fall_model import _Ensemble, make_net

    torch.manual_seed(0)
    nets = [make_net(16).eval() for _ in range(3)]
    x = np.random.default_rng(0).normal(size=(4, STEPS, FEAT)).astype(np.float32)
    with torch.no_grad():
        want = sum(torch.softmax(n(torch.from_numpy(x)), 1) for n in nets).numpy() / 3
    assert np.allclose(_Ensemble([n.state_dict() for n in nets])(x), want, atol=1e-5)


# ---------------- FALL_V6, раздел 7: «лежит» и удержание трека ----------------

STAND, LYING = (100.0, 100.0, 160.0, 280.0), (60.0, 230.0, 220.0, 290.0)
A = dict(fall_thr=0.9, ground_thr=0.7, still_s=2.0, still_motion=0.05, get_up_s=0.5, down_s=4.0,
         hold_iou=0.7, recall_s=1.5, carry_s=3.0, need_low=0.7, low_ratio=0.7)
V5 = {k: A[k] for k in ("fall_thr", "ground_thr", "still_s", "still_motion", "get_up_s", "down_s")}


class ByTrack(FallModelRule):
    """Вероятности — из кадров сценария: [(id, рамка, P)] на кадр."""

    def probs(self, ctx, x):
        return np.asarray([p for _, _, p in self.now], np.float32).reshape(-1, 3)


def play_frames(frames, **params):
    rule, out = ByTrack("cam-test", params), []
    for i, f in enumerate(frames):
        rule.now = f
        out += rule.update(RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480,
                                       [Track(tid, box, 0.9, 0) for tid, box, _ in f], poses={}))
    return out


def one(box, p, n, tid=1):
    return [[(tid, box, p)]] * n


def test_hold_still_person_whom_model_forgot():
    """Через 2 с неподвижности модель говорит «обычное», но рамка не сдвинулась — человек не вставал."""
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 2) + one(LYING, GROUND, 8) + one(LYING, OTHER, 40)
    assert play_frames(fr, **V5) == []
    assert len(play_frames(fr, **A)) == 1


def test_hold_lets_person_get_up():
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 2) + one(LYING, GROUND, 8) + one(STAND, OTHER, 60)
    assert play_frames(fr, **A) == []


def test_recall_fall_recognised_too_early():
    """Слабый сигнал в начале сбросился, а через секунду человек на полу — падение то же самое."""
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 1) + one(STAND, OTHER, 6) + one(LYING, GROUND, 40)
    assert play_frames(fr, **V5) == []
    assert len(play_frames(fr, **A)) == 1


def test_recall_is_short():
    """Оступился, а через 5 с лёг сам — не падение."""
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 1) + one(STAND, OTHER, 40) + one(LYING, GROUND, 60)
    assert play_frames(fr, **A) == []


def test_carry_fall_to_new_track_on_same_place():
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 2) + [[]] * 4 + one(LYING, GROUND, 40, tid=2)
    assert play_frames(fr, **V5) == []
    ev = play_frames(fr, **A)
    assert len(ev) == 1 and ev[0].participants[0].track_id == 2


def test_carry_not_to_neighbour_who_was_there_before():
    """Рядом уже лежал другой человек: чужое падение на него не переносим."""
    other = (2, LYING, GROUND)
    fr = [[(1, STAND, OTHER), other]] * 8 + [[(1, STAND, FALLING), other]] * 2 + [[other]] * 60
    assert play_frames(fr, **A) == []


def test_need_low_standing_person_is_not_fallen():
    """Модель ошиблась на стоящем: рамка в полный рост — события нет."""
    fr = one(STAND, OTHER, 8) + one(STAND, FALLING, 2) + one(STAND, GROUND, 60)
    assert len(play_frames(fr, **V5)) == 1
    assert play_frames(fr, **A) == []


def test_lying_down_by_self_no_event_in_v6a():
    assert play_frames(one(STAND, OTHER, 16) + one(LYING, GROUND, 60), **A) == []


# --- repeat_s (21.12): после тревоги камера молчит repeat_s секунд ---

def two_falls(gap_s):
    fall = lambda tid: (one(STAND, OTHER, 8, tid) + one(STAND, FALLING, 2, tid) + one(LYING, GROUND, 40, tid))
    return fall(1) + one(STAND, OTHER, int(gap_s * FPS), 3) + fall(2)


def test_repeat_off_two_falls_two_events():
    assert len(play_frames(two_falls(5), **V5)) == 2


def test_repeat_second_fall_within_repeat_s_is_silent():
    assert len(play_frames(two_falls(5), **V5, repeat_s=60)) == 1


def test_repeat_second_fall_after_repeat_s_is_alarm():
    assert len(play_frames(two_falls(5), **V5, repeat_s=5)) == 2
