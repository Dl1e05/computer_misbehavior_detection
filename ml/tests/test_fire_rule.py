"""Огонь: фильтр M из N и блики — на мок-детекторе, без весов и GPU."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.inference.fire import FireDetector, MockFireDetector
from vision.rules import RULES, RuleContext, build_rules, required_inputs

T0 = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)
W, H, HZ = 1000, 1000, 3                      # модель огня 3 раза в секунду
IMG = np.zeros((H, W, 3), np.uint8)

FIRE = (400, 400, 500, 520, 0.8, 1)           # очаг
FIRE_JIT = lambda i: (400 + i % 3 * 5, 400, 500 + i % 2 * 15, 520 + i % 3 * 10, 0.8, 1)   # дрожит
SMOKE = (300, 100, 600, 380, 0.7, 0)
ELSEWHERE = (50, 50, 120, 150, 0.8, 1)


def run(script, every_frame=1, image_fn=None, people=(), **params):
    """script — список прогонов модели; модель «запускается» на каждом every_frame-м кадре."""
    r = RULES["fire"]("cam-01", params)
    det = MockFireDetector(script)
    events, n = [], len(script) * every_frame
    for i in range(n):
        fire = det([IMG])[0] if i % every_frame == 0 else None
        img = image_fn(i // every_frame) if image_fn else IMG
        events += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / (HZ * every_frame)), W, H, list(people),
                                       image=img, fire=fire, fire_names={0: "smoke", 1: "fire"}))
    return events


def test_four_of_five_gives_event_with_bbox_no_participants():
    ev = run([[FIRE], [FIRE], [], [FIRE], [FIRE]])
    assert len(ev) == 1
    e = ev[0]
    assert e.incident_type == "fire" and e.event_type == "detection"
    assert e.participants == []
    assert e.bbox == (0.4, 0.4, 0.5, 0.52)


PERSON = Track(7, (380, 300, 560, 900), 0.9, 0)        # человек, «огонь» на его куртке — FIRE
SMALL_PERSON = Track(8, (480, 480, 520, 560), 0.9, 0)  # человек меньше очага: огонь выходит за него


def test_person_mask_drops_fire_on_person():
    assert run([[FIRE]] * 5, people=[PERSON], person_mask=True) == []


def test_person_mask_off_by_default():
    assert len(run([[FIRE]] * 5, people=[PERSON])) == 1


def test_person_mask_keeps_fire_away_from_person_and_big_fire():
    assert len(run([[ELSEWHERE]] * 5, people=[PERSON], person_mask=True)) == 1
    assert len(run([[FIRE]] * 5, people=[SMALL_PERSON], person_mask=True)) == 1


def test_three_of_five_no_event():
    assert run([[FIRE], [], [FIRE], [], [FIRE]]) == []


def test_flashes_in_different_places_no_event():
    assert run([[FIRE], [ELSEWHERE], [FIRE], [ELSEWHERE], [FIRE], [ELSEWHERE]]) == []


def test_long_fire_one_event():
    assert len(run([[FIRE]] * 60)) == 1


def test_fire_again_after_clear_gives_second_event():
    script = [[FIRE]] * 10 + [[]] * (HZ * 11) + [[FIRE]] * 10
    assert len(run(script, clear_s=10)) == 2


def test_short_gap_does_not_repeat_event():
    script = [[FIRE]] * 10 + [[]] * (HZ * 3) + [[FIRE]] * 10
    assert len(run(script, clear_s=10)) == 1


def test_second_fire_in_frame_is_reported_per_place():
    both = [[FIRE]] * 10 + [[FIRE, ELSEWHERE]] * 10
    assert len(run(both)) == 1                              # по умолчанию — как измерено в 1.0.0
    ev = run(both, per_place=True)
    assert [e.bbox for e in ev] == [(0.4, 0.4, 0.5, 0.52), (0.05, 0.05, 0.12, 0.15)]


def test_moving_growing_flame_stays_one_focus():
    grow = [[(400 - 4 * i, 400, 500 + 6 * i, 520, 0.8, 1)] for i in range(60)]
    assert len(run(grow, per_place=True)) == 1


def test_long_fire_reminds_every_repeat_s():
    burning = [[FIRE]] * (HZ * 100)
    assert len(run(burning, per_place=True, repeat_s=30)) == 4     # старт + напоминания ~30, 60, 90 с
    assert len(run(burning, repeat_s=30)) == 4


def test_no_reminder_after_fire_is_gone():
    assert len(run([[FIRE]] * 10 + [[]] * (HZ * 60), per_place=True, repeat_s=30)) == 1


def test_frames_without_model_run_are_ignored():
    # модель гоняется каждый 3-й кадр: пропуски между прогонами не считаются «нет огня»
    assert len(run([[FIRE]] * 5, every_frame=3)) == 1


def test_smoke_only_if_enabled():
    assert run([[SMOKE]] * 6) == []
    assert len(run([[SMOKE]] * 6, classes=["fire", "smoke"])) == 1


def test_low_conf_ignored():
    weak = (400, 400, 500, 520, 0.1, 1)
    assert run([[weak]] * 6) == []


def test_flicker_filter_drops_static_lamp():
    # лампа: рамка и яркость не меняются
    assert run([[FIRE]] * 6, flicker=True) == []


def test_flicker_filter_keeps_flame():
    def img(i):
        a = np.zeros((H, W, 3), np.uint8)
        a[400:520, 400:520] = 120 + (i % 2) * 80          # яркость пламени скачет
        return a
    assert len(run([[FIRE_JIT(i)] for i in range(6)], image_fn=img, flicker=True)) == 1


def test_reset():
    r = RULES["fire"]("cam-01", {})
    for i in range(3):
        r.update(RuleContext("cam-01", T0 + timedelta(seconds=i), W, H, [], fire=np.array([FIRE], np.float32)))
    r.reset()
    ev = r.update(RuleContext("cam-01", T0 + timedelta(seconds=4), W, H, [], fire=np.array([FIRE], np.float32)))
    assert ev == []


def test_no_weights_detector_is_unavailable_not_crash(tmp_path):
    d = FireDetector(str(tmp_path / "nope.pt"))
    assert not d.available and "нет весов" in d.reason
    out = d([IMG, IMG])
    assert len(out) == 2 and all(o.shape == (0, 6) for o in out)


def test_requires_fire():
    assert required_inputs(build_rules("cam-01", {"fire": {}})) == {"fire"}


def test_node_status_shows_disabled_rule():
    from vision.runtime.status import NodeStatus
    s = NodeStatus()
    s.set_camera("cam-01", "online")
    s.set_rule("cam-01", "fire", "off: нет весов")
    s.set_rule("cam-01", "zone_intrusion", "on")
    snap = s.snapshot()
    assert snap["cameras"][0]["rules"] == {"fire": "off: нет весов", "zone_intrusion": "on"}
    assert "fire: off" in s.describe()


# ---------- вторая ступень (v8): классификатор вырезки ----------

def test_crop_square_is_centered_and_padded():
    from vision.inference.fire import crop_square
    img = np.zeros((400, 600, 3), np.uint8)
    img[190:211, 290:311] = 255                                   # белый квадрат в центре рамки
    c = crop_square(img, (290, 190, 311, 211), size=160, k=2.0, min_side=0)
    assert c.shape == (160, 160, 3) and c[80, 80].min() == 255 and c[5, 5].max() == 0
    edge = crop_square(img, (0, 0, 60, 60), size=160)             # за краем кадра — серое
    assert tuple(edge[2, 2]) == (114, 114, 114) and edge[120, 120].max() == 0


def test_crop_square_big_box_matches_small_scale():
    from vision.inference.fire import crop_square
    img = np.zeros((1000, 1000, 3), np.uint8)
    img[300:700, 300:700] = 200
    c = crop_square(img, (300, 300, 700, 700), size=160, k=2.0)   # ветка с сильным уменьшением
    assert c.shape == (160, 160, 3) and c[80, 80].min() == 200 and c[20, 20].max() == 0


class FakeVerifier:
    """Вместо сети — заданные вероятности none / smoke / fire на каждую рамку."""

    def __new__(cls, probs, thr, fuse=False):
        from vision.inference.fire import FireVerifier
        v = object.__new__(FireVerifier)
        v.size, v.k, v.thr, v.fuse = 160, 2.0, thr, fuse
        v.probs = lambda crops: np.array(probs, np.float32)[:len(crops)]
        return v


def test_verifier_drops_rejected_boxes_and_sets_confidence():
    v = FakeVerifier([[.1, .0, .9], [.9, .0, .1], [.2, .7, .1]], {"fire": 0.5, "smoke": 0.6})
    dets = [np.array([FIRE, ELSEWHERE], np.float32), np.empty((0, 6), np.float32), np.array([SMOKE], np.float32)]
    out = v.filter([IMG] * 3, dets, {0: "smoke", 1: "fire"})
    assert [len(o) for o in out] == [1, 0, 1]
    assert out[0][0][4] == pytest.approx(0.9) and tuple(out[0][0][:4]) == FIRE[:4]
    assert out[2][0][5] == 0


def test_verifier_does_not_turn_smoke_into_fire():
    v = FakeVerifier([[.0, .1, .9]], {"fire": 0.5, "smoke": 0.5})
    assert len(v.filter([IMG], [np.array([SMOKE], np.float32)], {0: "smoke", 1: "fire"})[0]) == 0


def test_verifier_fused_score_is_mean_with_detector_conf():
    v = FakeVerifier([[.6, .0, .4]], {"fire": 0.55, "smoke": 0.5}, fuse=True)      # (0.4 + 0.8) / 2 = 0.6
    out = v.filter([IMG], [np.array([FIRE], np.float32)], {0: "smoke", 1: "fire"})[0]
    assert len(out) == 1 and out[0][4] == pytest.approx(0.6)


def test_missing_verifier_weights_switch_model_off(tmp_path):
    w = tmp_path / "model.pt"
    w.write_bytes(b"x")
    d = FireDetector(weights=str(w), verifier=str(tmp_path / "no.pt"))
    assert not d.available and "второй ступени" in d.reason
