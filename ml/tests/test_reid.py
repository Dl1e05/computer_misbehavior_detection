"""Хозяин вещи по внешности (reid): правило без настоящей модели и сама модель, если веса есть."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import vision.rules  # noqa: F401  (правила — раньше analytics: иначе круговой импорт)
from test_objects_camera_guard import AT, OWNER, STRANGER, Scene, kinds
from vision.inference import reid

WEIGHTS = Path(__file__).resolve().parents[1] / "weights/reid/1.0.0/model.pt"


def by_shirt(calls):
    """Вместо модели: синяя рубашка — хозяин, красная — чужой."""
    def look(image, bbox):
        calls.append(bbox)
        x1, y1, x2, y2 = (int(v) for v in bbox)
        b, _, r = image[y1 + 20:y2 - 20, x1:x2].reshape(-1, 3).mean(0)
        return np.array([1.0, 0.0]) if b > r else np.array([0.0, 1.0])
    return look


def desk(monkeypatch, calls=None):
    monkeypatch.setattr(reid, "load", lambda w: by_shirt(calls if calls is not None else []))
    s = Scene("object_taken", classes=["laptop"], confirm_s=2, reid={"weights": "x", "thr": 0.6}).step(6, at=None)
    for x in range(230, AT[0] + 1, 25):
        s.step(0.25, at=(x, AT[1]), persons=[(OWNER, x + 50)])
    return s.step(4, persons=[(OWNER, AT[0] + 50)]).step(4)


def take(s, who):
    s.step(1.5, persons=[(who, 480)]).step(1, at=None, persons=[(who, 480)])
    return kinds(s.step(8, at=None, persons=[(who, 900)]))


def test_owner_with_new_track_number_takes_his_thing(monkeypatch):
    assert take(desk(monkeypatch), (55, OWNER[1])) == []


def test_other_person_is_a_signal(monkeypatch):
    assert take(desk(monkeypatch), STRANGER) == ["object_taken"]


def test_model_is_not_called_every_frame(monkeypatch):
    calls = []
    desk(monkeypatch, calls).step(20, persons=[(STRANGER, 700)])
    assert 0 < len(calls) <= 35                                              # ~34 с сцены, 4 кадра в секунду


def test_no_weights_falls_back_to_clothes_color():
    s = Scene("object_taken", classes=["laptop"], reid={"weights": "weights/reid/nothing.pth"})
    assert s.rule.watcher.reid is None


@pytest.mark.skipif(not WEIGHTS.is_file(), reason="нет весов")
def test_real_model_gives_unit_vector_and_skips_tiny_people():
    m = reid.load(str(WEIGHTS))
    im = np.random.default_rng(0).integers(0, 255, (400, 300, 3), np.uint8)
    v = m(im, (50, 50, 150, 350))
    assert v.shape == (512,) and abs(np.linalg.norm(v) - 1) < 1e-4 and float(v @ m(im, (50, 50, 150, 350))) > 0.999
    assert m(im, (0, 0, 10, 20)) is None
