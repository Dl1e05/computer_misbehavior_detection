"""check_room.py: что считается найденной вещью и чтение таблицы. Без модели и видео."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/objects"))
import check_room as C  # noqa: E402


def frame(*boxes):
    return np.array(boxes, np.float32).reshape(-1, 6)


def test_thing_must_stay_in_half_of_the_frames():
    bag, blink = (10, 10, 60, 60, 0.6, 0), (300, 300, 340, 340, 0.9, 2)
    got = C.steady([frame(bag, blink), frame(bag), frame(bag), frame()])
    assert [(t["cls"], t["share"]) for t in got] == [(0, 0.75)]


def test_two_same_things_side_by_side_are_two():
    a, b = (10, 10, 60, 60, 0.6, 0), (70, 10, 120, 60, 0.5, 0)
    assert len(C.steady([frame(a, b)] * 3)) == 2


def test_table_is_created_and_read_from_excel(tmp_path):
    clip = tmp_path / "A_301_1.mp4"
    assert C.expected(tmp_path, [clip]) == {} and (tmp_path / "things.csv").exists()
    (tmp_path / "things.csv").write_text("file;bag;laptop;phone;mouse;monitor;keyboard\nA_301_1.mp4;4;;0;1;;\n", encoding="utf-8-sig")
    assert C.expected(tmp_path, [clip]) == {"A_301_1.mp4": {"bag": 4, "phone": 0, "mouse": 1}}
