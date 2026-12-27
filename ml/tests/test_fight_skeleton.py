"""M2: признаки группы, скелетный scorer и окна для обучения — без GPU и без настоящих весов."""
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

from vision.analytics.fight_features import FEAT, PERSONS, PRESENT, T_STEPS, flip_x, group_tensor
from vision.analytics.fight_scorer import FrameObs, make_scorer

T0 = datetime(2026, 12, 2, tzinfo=timezone.utc)
ROOT = Path(__file__).resolve().parents[1]


def person(x, y, h=100.0, seed=0):
    rng = np.random.default_rng(seed)
    k = np.zeros((17, 3), np.float32)
    k[:, 0] = x + rng.uniform(0, h / 3, 17)
    k[:, 1] = y + rng.uniform(0, h, 17)
    k[:, 2] = 0.9
    return (x, y, x + h / 3, y + h), k


def window(shift=0.0, scale=1.0, n=16):
    out = []
    for i in range(n):
        b1, k1 = person(100 + i, 100, seed=i)
        b2, k2 = person(130 - i, 100, seed=100 + i)
        tr = lambda b: tuple(v * scale + shift for v in b)  # noqa: E731
        k1, k2 = k1.copy(), k2.copy()
        for k in (k1, k2):
            k[:, :2] = k[:, :2] * scale + shift
        out.append(FrameObs(T0 + timedelta(seconds=i / 8), {1: tr(b1), 2: tr(b2)}, {1: k1, 2: k2}))
    return out


def test_group_tensor_shape_and_presence():
    x = group_tensor(window(), [1, 2])
    assert x.shape == (T_STEPS, PERSONS, FEAT)
    assert (x[:, :2, PRESENT] == 1).all() and (x[:, 2, PRESENT] == 0).all()   # третьего человека нет


def test_group_tensor_does_not_depend_on_position_and_distance():
    a = group_tensor(window(), [1, 2])
    b = group_tensor(window(shift=500, scale=2.5), [1, 2])
    assert np.allclose(a, b, atol=1e-4)


def test_short_window_is_padded_at_start():
    x = group_tensor(window(n=5), [1, 2])
    assert (x[:11] == 0).all() and (x[11:, 0, PRESENT] == 1).all()


def test_flip_twice_is_identity():
    x = group_tensor(window(), [1, 2])
    assert np.allclose(flip_x(flip_x(x)), x)


@pytest.fixture()
def weights(tmp_path):
    torch = pytest.importorskip("torch")
    from vision.analytics.fight_model import FightGRU

    p = tmp_path / "m2.pt"
    torch.save({"state_dict": FightGRU().state_dict(), "features": {"kpt_conf": 0.3}}, p)
    return p


def test_skeleton_scorer_gives_probability(weights):
    s = make_scorer("skeleton", {"weights": str(weights)})
    v = s.score(window(), [1, 2], 2.0)
    assert 0.0 <= v <= 1.0
    assert s.score(window(n=2), [1, 2], 2.0) == 0.0


def test_fight_rule_runs_with_skeleton_scorer(weights):
    from vision.analytics.tracker import Track
    from vision.rules import RULES, RuleContext

    r = RULES["fight"]("cam-01", {"scorer": "skeleton", "scorer_params": {"weights": str(weights)},
                                  "suspect_thr": 0.0})
    events = []
    for f in window():
        tracks = [Track(t, b, 0.9, 0) for t, b in f.boxes.items()]
        events += r.update(RuleContext("cam-01", f.ts, 1000, 1000, tracks, poses=f.poses))
    assert any(e.event_type == "suspicion" for e in events)


def test_training_windows_match_rule_view(tmp_path):
    sys.path.insert(0, str(ROOT / "training" / "fight"))
    import random

    from train_skeleton import clip_windows

    w = window()
    fi, tid, box, kpt = [], [], [], []
    for i, f in enumerate(w):
        for t in f.boxes:
            fi.append(i)
            tid.append(t)
            box.append(f.boxes[t])
            kpt.append(f.poses[t])
    p = tmp_path / "clip.npz"
    np.savez(p, t=np.arange(len(w), dtype=np.float32) / 8, wh=np.array([1000, 1000]), fi=np.array(fi),
             tid=np.array(tid), box=np.array(box, np.float32), conf=np.ones(len(fi), np.float32),
             kpt=np.array(kpt, np.float32), has_kpt=np.ones(len(fi), bool))
    bag = clip_windows(p, 2.0, 1.0, 1, 100, random.Random(0))
    assert bag.shape[1:] == (T_STEPS, PERSONS, FEAT)
    assert np.allclose(bag[-1].astype(np.float32), group_tensor(w, [1, 2]), atol=1e-2)   # последнее окно = как в правиле


def test_solo_adds_people_outside_groups():
    from vision.analytics.fight_scorer import candidate_groups

    boxes = {1: (0, 0, 10, 40), 2: (5, 0, 15, 40), 3: (500, 0, 510, 40)}
    assert candidate_groups(boxes) == [[1, 2]]
    assert sorted(candidate_groups(boxes, solo=True)) == [[1, 2], [3]]


def test_fight_rule_solo_scores_single_person(weights):
    from vision.analytics.tracker import Track
    from vision.rules import RULES, RuleContext

    r = RULES["fight"]("cam-01", {"scorer": "skeleton", "scorer_params": {"weights": str(weights)},
                                  "suspect_thr": 0.0, "solo": True})
    events = []
    for f in window():
        tracks = [Track(1, f.boxes[1], 0.9, 0)]                      # второго детектор не видит
        events += r.update(RuleContext("cam-01", f.ts, 1000, 1000, tracks, poses={1: f.poses[1]}))
    assert any(e.event_type == "suspicion" for e in events)


@pytest.fixture()
def video_weights(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from vision.analytics.fight_video import build_model

    p = tmp_path / "m3.pt"
    torch.save({"state_dict": build_model(pretrained=False).state_dict()}, p)
    return p


def test_crop_box_is_square_inside_frame():
    from vision.analytics.fight_video import crop_box

    b = crop_box(window(), [1, 2], (300, 250))
    assert b[2] - b[0] == b[3] - b[1] and b[0] >= 0 and b[1] >= 0 and b[2] <= 300 and b[3] <= 250


def test_rule_two_stages_confirmation_from_video_model(weights, video_weights):
    from vision.analytics.tracker import Track
    from vision.rules import RULES, RuleContext

    r = RULES["fight"]("cam-01", {"scorer": "skeleton", "scorer_params": {"weights": str(weights)},
                                  "confirm_scorer": "video_model",
                                  "confirm_scorer_params": {"weights": str(video_weights), "device": "cpu"},
                                  "suspect_thr": 0.0, "confirm_thr": 0.0, "image_max": 320})
    img = np.full((720, 1280, 3), 128, np.uint8)
    events = []
    for f in window():
        tracks = [Track(t, b, 0.9, 0) for t, b in f.boxes.items()]
        events += r.update(RuleContext("cam-01", f.ts, 1280, 720, tracks, poses=f.poses, image=img))
    kinds = [e.event_type for e in events]
    assert kinds[0] == "suspicion" and "confirmation" in kinds
    assert len({e.episode_id for e in events}) == 1
    assert r._window[-1].image.shape[1] == 320                     # кадры окна хранятся уменьшенными


def _run_scan(weights, video_weights, scan_every_s, n=40, **extra):
    from vision.analytics.tracker import Track
    from vision.rules import RULES, RuleContext

    r = RULES["fight"]("cam-01", {"scorer": "skeleton", "scorer_params": {"weights": str(weights)},
                                  "confirm_scorer": "video_model",
                                  "confirm_scorer_params": {"weights": str(video_weights), "device": "cpu"},
                                  "suspect_thr": 1.01, "confirm_thr": 0.0, "image_max": 160,
                                  "scan_every_s": scan_every_s, "scan_groups": 1, **extra})
    img = np.full((720, 1280, 3), 128, np.uint8)
    events = []
    for i in range(n):                                   # ступень 1 молчит (порог > 1)
        f = window(n=n)[i]
        tracks = [Track(t, b, 0.9, 0) for t, b in f.boxes.items()]
        events += r.update(RuleContext("cam-01", f.ts, 1280, 720, tracks, poses=f.poses, image=img))
    return events


def test_scan_finds_fight_when_stage1_silent(weights, video_weights):
    ev = _run_scan(weights, video_weights, 1.0)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]   # одна пара, без повторов за 5 с
    assert ev[0].episode_id == ev[1].episode_id


def test_scan_off_is_stage1_only(weights, video_weights):
    assert _run_scan(weights, video_weights, 0.0, n=20) == []


def test_scan_full_frame_confirms_with_people_of_frame(weights, video_weights):
    ev = _run_scan(weights, video_weights, 1.0, scan_groups=0, scan_full=True)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]
    assert {p.track_id for p in ev[1].participants} == {1, 2}


def test_confirm_hits_2_waits_for_next_window(weights, video_weights):
    ev = _run_scan(weights, video_weights, 1.0, confirm_hits=2)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]       # эпизод не погас без ступени 1
    assert ev[0].episode_id == ev[1].episode_id
    assert (ev[1].occurred_at - ev[0].occurred_at).total_seconds() >= 1.0
    assert _run_scan(weights, video_weights, 1.0, confirm_hits=2, confirm_thr=1.01) == []


def test_swin_arch_head_and_input():
    pytest.importorskip("torchvision")
    from vision.analytics.fight_video import ARCHS, build_model, head, to_input

    assert head(build_model(arch="swin3d_t")).out_features == 2
    size = ARCHS["swin3d_t"][0]
    x = to_input(np.zeros((16, size, size, 3), np.uint8), "swin3d_t")
    _, mean, std = ARCHS["swin3d_t"]
    assert x.shape == (3, 16, size, size) and np.allclose(x[:, 0, 0, 0], -mean / std)   # своя нормировка


def _crowd(n_people=6, n=16):
    """Толпа: пары рядом и одиночки — несколько групп на кадр, как на cam-hall."""
    out = []
    for i in range(n):
        boxes, poses = {}, {}
        for t in range(n_people):
            b, k = person(100 + 60 * t + (t % 2) * -40 + i, 100 + 5 * t, seed=17 * t + i)
            boxes[t + 1], poses[t + 1] = b, k
        out.append(FrameObs(T0 + timedelta(seconds=i / 8), boxes, poses))
    return out


def test_score_many_equals_score_one_by_one(weights):
    from vision.analytics.fight_scorer import candidate_groups, score_groups

    s = make_scorer("skeleton", {"weights": str(weights)})
    w = _crowd()
    groups = candidate_groups(w[-1].boxes, solo=True)
    assert len(groups) >= 3
    one = [s.score(w, g, 2.0) for g in groups]
    assert np.allclose(s.score_many(w, groups, 2.0), one, atol=1e-6)
    assert np.allclose(score_groups(s, w, groups, 2.0), one, atol=1e-6)
    assert s.score_many(w, [], 2.0) == []
    assert s.score_many(w[:2], groups, 2.0) == [0.0] * len(groups)      # короткое окно — как score


def test_score_groups_falls_back_to_score():
    from vision.analytics.fight_scorer import score_groups

    class One:
        needs_images = False

        def score(self, window, group, window_s=None):
            return 0.1 * len(group)

    assert score_groups(One(), [], [[1], [1, 2]], 2.0) == pytest.approx([0.1, 0.2])


def test_fight_rule_batched_gives_same_events(weights, monkeypatch):
    """Ступень 1 пачкой (score_many) и по одной (score) — те же события в том же порядке."""
    from vision.analytics.fight_scorer import SkeletonFightScorer
    from vision.analytics.tracker import Track
    from vision.rules import RULES, RuleContext

    def run():
        r = RULES["fight"]("cam-01", {"scorer": "skeleton", "scorer_params": {"weights": str(weights)},
                                      "suspect_thr": 0.3, "confirm_thr": 0.35, "solo": True})
        out = []
        for f in _crowd(n=40):
            tracks = [Track(t, b, 0.9, 0) for t, b in f.boxes.items()]
            out += [(e.event_type, e.confidence, tuple(p.track_id for p in e.participants))
                    for e in r.update(RuleContext("cam-01", f.ts, 1000, 1000, tracks, poses=f.poses))]
        return out

    batched = run()
    assert batched                                                          # события есть — сравнение не пустое
    monkeypatch.delattr(SkeletonFightScorer, "score_many")
    assert run() == batched
