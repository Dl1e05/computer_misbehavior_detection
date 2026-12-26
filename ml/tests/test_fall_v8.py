"""FALL_V8: деление по комнатам и веса рецептов (без видео и видеокарты)."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "training/fall")]

videos_v8 = pytest.importorskip("videos_v8")
if not videos_v8.OUT.exists():
    pytest.skip("нет списка роликов", allow_module_level=True)
import train_v8 as T  # noqa: E402


def test_room_and_source_in_one_part():
    room, src = defaultdict(set), defaultdict(set)
    for r, p, _ in videos_v8.read_v8():
        room[r.group].add(p)
        if r.source != "meva":
            src[r.source].add(p)
    assert all(len(p) == 1 for p in [*room.values(), *src.values()])


def test_no_lab_no_dark_no_repeat():
    rows = [r for r, _, _ in videos_v8.read_v8()]
    lab = {x for f in ("safer_lab_records.txt", "safer_train_records.txt") for x in (ROOT / "data/splits" / f).read_text(encoding="utf-8").split()}
    assert not [r for r in rows if T.record_of(r.video_id) in lab or "Full-Dataset" in r.file or "safer/lab" in r.file or "safer/train" in r.file]
    assert not [r for r in rows if "night" in r.tags.split(";")]
    assert len({r.video_id for r in rows}) == len(rows)


def test_rooms_recipe_keeps_class_mass_and_evens_rooms():
    src = np.array(["hare"] * 90 + ["le2i"] * 10 + ["meva"] * 50)
    grp = np.array(["hare"] * 90 + ["r1"] * 7 + ["r2"] * 3 + ["m"] * 50)
    y = np.array([2] * 60 + [1] * 30 + [2] * 10 + [1] * 50)
    key = np.array([f"{s}{m}" for s, m in zip(src, y)])
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    w = (1 / np.sqrt(cnt))[inv]
    v = w * T.boost("rooms", src, grp, y)
    for m in (1, 2):
        assert v[y == m].sum() == pytest.approx(w[y == m].sum())
        mass = [v[(y == m) & (grp == g)].sum() for g in np.unique(grp[y == m])]
        assert max(mass) == pytest.approx(min(mass))
    assert T.boost("all", src, grp, y) is None


def test_old_recipe_uses_only_old_clips():
    data = videos_v8.read_v8()
    y, vid = np.ones(len(data), int), np.arange(len(data))
    use = T.arrays("old", y, vid, data)[1]
    assert use.sum() == sum(o for _, _, o in data) and T.arrays("all", y, vid, data)[1].all()
