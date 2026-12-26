"""Приём своих роликов с ударами: training/strike/own_check.py."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/strike"))
import own_check as O  # noqa: E402

ROOM = cv2.resize(np.random.default_rng(0).integers(70, 220, (18, 32, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_CUBIC)


def clip(path, size=(1280, 720), gain=1.0, shift=0, n=20):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, size)
    if not w.isOpened():
        pytest.skip("нет кодека mp4v")
    for i in range(n):
        im = np.roll(ROOM, shift * i, 1)
        w.write(cv2.resize((im * gain).astype(np.uint8), size))
    w.release()


def test_good_clip_and_roles(tmp_path):
    clip(tmp_path / "1_P1_kick_1.mp4")
    clip(tmp_path / "2_life_1.mp4")
    rows, bad, warn = O.check(tmp_path)
    assert not bad and [r["role"] for r in rows] == ["train", "test"] and rows[0]["person"] == "P1"
    assert not [w for w in warn if ".mp4" in w]                       # к самим роликам вопросов нет
    assert any("людей с ударами" in w for w in warn)


def test_same_person_in_both_rooms_is_error(tmp_path):
    clip(tmp_path / "1_P1_kick_1.mp4")
    clip(tmp_path / "2_P1_hand_1.mp4")
    assert any("P1" in b for b in O.check(tmp_path)[1])


def test_wrong_name_and_broken_file(tmp_path):
    clip(tmp_path / "video_1.mp4")
    (tmp_path / "1_P2_kick_1.mp4").write_bytes(b"not a video")
    assert len(O.check(tmp_path)[1]) == 2


@pytest.mark.parametrize("kw,word", [({"size": (640, 360)}, "качество"), ({"gain": .15}, "темно"), ({"shift": 12}, "двигалась"),
                                     ({"size": (720, 1280)}, "вертикально")])
def test_warnings(tmp_path, kw, word):
    clip(tmp_path / "1_P1_kick_1.mp4", **kw)
    assert any(word in w for w in O.check(tmp_path)[2])
