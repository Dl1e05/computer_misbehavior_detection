"""Выравнивание рамок по фону в training/theft/own_theft.py."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/theft"))
from own_theft import move  # noqa: E402

BOX = np.float32([[100, 200, 140, 220, 0.7, 1]])


def test_shift_moves_box_and_keeps_score():
    out = move(BOX, np.float32([[1, 0, -10], [0, 1, 5]]))
    assert np.allclose(out, [[90, 205, 130, 225, 0.7, 1]])
    assert np.allclose(BOX[0, :4], [100, 200, 140, 220])          # исходные рамки не испорчены


def test_scale_changes_size_around_centre():
    out = move(BOX, np.float32([[2, 0, 0], [0, 2, 0]]))
    assert np.allclose(out[0, :4], [200, 400, 280, 440])


def test_no_boxes():
    assert len(move(np.zeros((0, 6), np.float32), np.float32([[1, 0, 3], [0, 1, 0]]))) == 0
