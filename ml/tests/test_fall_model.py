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


def test_found_lying_person_is_visible_between_searches():
    """Трекер потерял лежащего, поиск находит: эфир видит его и после пустого поиска, но не дольше SHOW_FOUND_S."""
    from vision.rules.fall_track import TrackRepair

    rule = Scripted([GROUND], fall_thr=0.9)
    answers = [[(BOX, 0.7, kp())]]
    rule.repair = TrackRepair(lambda im, box: answers[0])
    ctx = lambda i, tr: RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, tr,  # noqa: E731
                                    poses={1: kp()} if tr else {}, image=IMG)
    for i in range(8):
        rule.update(ctx(i, [Track(1, BOX, 0.9, 0)]))
    assert rule.found_people() == []
    for i in range(8, 13):
        rule.update(ctx(i, []))
    assert [t.track_id for t, _ in rule.found_people()] == [1]
    answers[0] = []
    rule.update(ctx(13, []))
    assert len(rule.found_people()) == 1
    for i in range(14, 24):
        rule.update(ctx(i, []))
    assert rule.found_people() == []


def test_lying_without_seen_fall_is_shown_but_no_event():
    rule = Scripted([GROUND], fall_thr=0.9)
    ev = []
    for i in range(40):
        ev += rule.update(RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480,
                                      [Track(1, (60.0, 230.0, 220.0, 290.0), 0.9, 0)], poses={}))
    assert rule.phase_of(1) == "lying" and ev == []
    assert run(sit := Scripted([GROUND], fall_thr=0.9), 40) == [] and sit.phase_of(1) == "upright"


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


# ---------------- prepare: один прогон на все камеры ----------------

class SumNet:
    """Вместо GRU: P зависит от окна человека, поэтому перепутанные камеры дали бы другие события."""
    config: dict = {}

    def __init__(self):
        from vision.rules.fall_track import SharedBatch
        self.runs, self.broken = [], False
        self.batch = SharedBatch(self)

    def __call__(self, x):
        if not len(x):                                                # как FallScorer: без людей не считает
            return np.zeros((0, 3), np.float32)
        self.runs.append(len(x))
        if self.broken and (len(x) > 1 or x[0, -1, 5] > 1.5):       # 1.5 роста — признак «плохой» камеры
            raise ValueError("сбой прогона")
        low = x[:, -1, 5] < 0.6                                       # рамка стала ниже 0.6 от начала окна
        lying = x[:, -1, 4] > 1.5 * x[:, -1, 5]                       # или шире, чем выше
        return np.where(low[:, None], FALLING, np.where(lying[:, None], GROUND, OTHER)).astype(np.float32)

    def ask(self, x):
        return self.batch.add(x)


IMG = np.zeros((480, 640, 3), np.uint8)
CAMS = 3


def make(net, find=lambda im, box: [], n=CAMS):
    from vision.rules.fall_track import TrackRepair
    rules = [FallModelRule(f"cam-{c}", dict(V5, swap_guard=True)) for c in range(n)]
    for r in rules:
        r.scorer, r.repair = net, TrackRepair(find)
    return rules


def scene(c, i):
    """Камера c, кадр i: человек падает на кадре 10 + 3c, через 4 кадра трекер его теряет; рядом стоит другой."""
    at, dx = 10 + 3 * c, 5.0 * c
    box = STAND if i < at else LYING
    tr = [] if at + 4 <= i < at + 40 else [Track(1, tuple(v + dx * (k % 2 == 0) for k, v in enumerate(box)), 0.9, 0)]
    if c != 1:
        tr.append(Track(2, (400.0, 100.0, 460.0, 280.0), 0.8, 0))
    return RuleContext(f"cam-{c}", T0 + timedelta(seconds=i / FPS), 640, 480, tr, poses={2: kp(430.0)}, image=IMG)


def step(rules, i, stages=(0, 1)):
    ctx = [scene(c, i) for c in range(len(rules))]
    for s in stages:
        for r, x in zip(rules, ctx):
            r.prepare(x, s)
    return [r.update(x) for r, x in zip(rules, ctx)]


def near_floor(im, box):
    return [((62.0, 231.0, 221.0, 289.0), 0.7, kp())]


def memory(rule):
    """Всё, что правило помнит о треках: окна, фазы, счётчики."""
    return {tid: repr({k: v for k, v in vars(s).items()}) for tid, s in rule._state.items()}, repr(rule.repair.mem)


@pytest.mark.parametrize("stages", [(0, 1), (0,), (1,)])
def test_prepare_does_not_change_anything(stages):
    alone, joint = make(SumNet(), near_floor), make(SumNet(), near_floor)
    total = 0
    for i in range(90):
        want, got = step(alone, i, ()), step(joint, i, stages)
        assert got == want
        assert [memory(r) for r in joint] == [memory(r) for r in alone]
        total += sum(map(len, want))
    assert total == CAMS                                                # падение на каждой камере узнано один раз


def test_people_of_all_cameras_go_in_one_run():
    net = SumNet()
    rules = make(net)
    step(rules, 0)
    assert net.runs == [5]                                              # 2 + 1 + 2 человека
    net.runs.clear()
    step(rules, 1, ())
    assert net.runs == [2, 1, 2]


def test_lost_people_of_all_cameras_are_searched_in_one_run():
    from vision.rules.fall_track import SharedBatch

    class Finder:
        runs = []

        def __init__(self):
            self.batch = SharedBatch(lambda x: self.runs.append(len(x)) or [[((62.0, 231.0, 221.0, 289.0), 0.7, kp())]] * len(x))

        def ask(self, im, boxes):
            job = self.batch.add(np.asarray(boxes))
            return job.result
    rules = make(SumNet(), Finder())
    for i in range(14):
        for r in rules:                                                 # на всех камерах одно и то же: теряем разом
            r.update(scene(0, i))
    ctx = [scene(0, 14) for _ in rules]
    for s in (0, 1):
        for r, x in zip(rules, ctx):
            r.prepare(x, s)
    assert Finder.runs == [CAMS]
    for r, x in zip(rules, ctx):
        r.update(x)
        assert r._state[1].last_seen == pytest.approx(14 / FPS)         # находка применена на этом же кадре
    assert Finder.runs == [CAMS]


def test_no_people_no_run():
    net = SumNet()
    rule = make(net, n=1)[0]
    ctx = RuleContext("cam-0", T0, 640, 480, [], poses={}, image=IMG)
    rule.prepare(ctx, 0)
    rule.prepare(ctx, 1)
    assert rule.update(ctx) == [] and net.runs == []


@pytest.mark.parametrize("stages", [(0,), (0, 1)])
def test_reset_between_prepare_and_update(stages):
    net, clean = SumNet(), SumNet()
    rules, fresh = make(net), make(clean)
    for i in range(12):
        step(rules, i)
        step(fresh[1:], i)                                              # сдвиг камер не важен: ниже сверяем только нулевую
    ctx = [scene(c, 12) for c in range(CAMS)]
    for s in stages:
        for r, x in zip(rules, ctx):
            r.prepare(x, s)
    rules[0].reset()
    net.runs.clear()
    assert rules[0].update(ctx[0]) == fresh[0].update(ctx[0])           # как первый кадр новой камеры
    assert memory(rules[0]) == memory(fresh[0])
    for r, x in zip(rules[1:], ctx[1:]):
        r.update(x)
    assert net.runs[0] == 2 and sum(net.runs) == 2 + len(rules[1]._state) + len(rules[2]._state)


def test_frame_dropped_before_update_does_not_leak():
    """Кадр оборвался после prepare (сбой другой камеры): следующий кадр считается по своим трекам."""
    for stages in ((0,), (0, 1)):
        net = SumNet()
        rule = make(net, n=1)[0]
        old, new = scene(0, 0), scene(0, 1)
        new.tracks = new.tracks[:1]
        for s in stages:
            rule.prepare(old, s)
        for s in (0, 1):
            rule.prepare(new, s)
        rule.update(new)
        assert net.runs == [1]                                          # окна старого кадра (двое) не считали
        rule.prepare(old, 0)
        rule.update(new)                                                # и update чужого кадра идёт обычным путём
        assert rule._ahead is None and rule.repair.half is None


def test_failed_run_hits_only_its_camera():
    net = SumNet()
    rules = make(net)[1:2] + make(net)[1:2]                             # две камеры по одному человеку
    ctx = [scene(1, 0), scene(1, 0)]
    for r, x in zip(rules, ctx):
        r.update(x)
    ctx = [scene(1, 1), scene(1, 1)]
    ctx[1].tracks = [Track(1, (100.0, 0.0, 160.0, 400.0), 0.9, 0)]      # вдвое выше прежнего
    net.broken = True
    for s in (0, 1):
        for r, x in zip(rules, ctx):
            r.prepare(x, s)
    assert rules[0].update(ctx[0]) == []
    with pytest.raises(ValueError):
        rules[1].update(ctx[1])
    net.broken = False
    ctx = [scene(1, 2), scene(1, 2)]
    for s in (0, 1):
        for r, x in zip(rules, ctx):
            r.prepare(x, s)
    assert [r.update(x) for r, x in zip(rules, ctx)] == [[], []]        # следующий кадр — как обычно


def test_failed_search_raises_in_update_not_in_prepare():
    def boom(im, box):
        raise ValueError("сбой поиска")
    rule = make(SumNet(), boom, n=1)[0]
    for i in range(14):
        step([rule], i)
    ctx = scene(0, 14)                                                  # трек пропал — нужен поиск
    rule.prepare(ctx, 0)
    rule.prepare(ctx, 1)
    with pytest.raises(ValueError):
        rule.update(ctx)
    step([rule], 15)


def test_own_probs_are_used_after_prepare():
    script = [OTHER] * 8 + [FALLING] * 3 + [GROUND] * 60
    rule, out = Scripted(script, fall_thr=0.9, still_s=2.0), []
    for i in range(len(script)):
        ctx = RuleContext("cam-test", T0 + timedelta(seconds=i / FPS), 640, 480, [Track(1, BOX, 0.9, 0)], poses={1: kp()})
        rule.prepare(ctx, 0)
        rule.prepare(ctx, 1)
        out += rule.update(ctx)
    assert len(out) == 1


def test_scorer_is_shared_and_joint_answer_is_the_same(tmp_path):
    import torch
    from vision.rules.fall_model import FallScorer, make_net

    torch.manual_seed(0)
    path = tmp_path / "w.pt"
    torch.save({"state_dicts": [make_net().state_dict() for _ in range(5)], "config": {}}, path)
    a, b = (FallModelRule(c, {"weights": str(path)}) for c in ("cam-1", "cam-2"))
    assert a.scorer is b.scorer
    xs = [np.random.default_rng(i).normal(size=(n, STEPS, FEAT)).astype(np.float32) for i, n in enumerate((1, 4, 2))]
    jobs = [a.scorer.ask(x) for x in xs]
    for j, x in zip(jobs, xs):
        assert np.allclose(j.result(), a.scorer(x), atol=1e-6)
