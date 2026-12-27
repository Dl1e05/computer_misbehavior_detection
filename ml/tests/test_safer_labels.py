"""SAFER: разбор разметки и подсчёт событий (training/fall/safer_prep.py, test_safer.py) — без видео и GPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/fall"))
from safer_prep import falls, record_of, unlabelled  # noqa: E402
from test_safer import place, score  # noqa: E402

ACTS = [("walk", 1.0, 10.0), ("fall", 10.0, 11.0), ("lie_down", 11.0, 15.0), ("getting_up", 15.0, 17.0),
        ("fall", 30.0, 31.0), ("lying_down", 31.0, 32.0), ("getting_up", 32.0, 33.0), ("sit", 33.0, 60.0)]


def video(dur=80.0):
    fs = [{**f, "excluded": "", "tail": False} for f in falls(ACTS)]
    return {"record": "r_p1", "person": "p1", "duration": dur, "falls": fs, "unlabelled": unlabelled(ACTS, dur), "actions": ACTS}


def test_record_names():
    assert record_of("Day_02_P01_Camera_02") == "Day_02_P01"
    assert record_of("day_normal_p05_cam2") == "day_normal_p05"
    assert record_of("dec_05_2020_fall_p001_d04") == "dec_05_2020_fall_p001"


def test_falls_need_three_seconds_on_floor():
    assert [(f["start"], f["up"], f["valid"]) for f in falls(ACTS)] == [(10.0, 15.0, True), (30.0, 32.0, False)]


def test_unlabelled_gaps():
    assert unlabelled(ACTS, 80.0) == [(17.0, 30.0), (60.0, 80.0)]


def test_place():
    v = video()
    assert place(v, 13.0) == ("hit", 0)
    assert place(v, 33.5) == ("other_fall", 1)
    assert place(v, 25.0)[0] == "unlabelled"
    assert place(v, 40.0) == ("false", "sit")


def test_score():
    m = score({"r_p1_d01": video()}, {"r_p1_d01": {"v5": [13.0, 14.0, 25.0, 40.0]}}, "v5")
    assert (m["found"], m["pairs"], m["false"], m["delay_p50"]) == (1, 1, 1, 3.0)
    assert abs(m["calm_hours"] * 3600 - (80 - 7 - 33)) < 2 and len(m["unlabelled_events"]) == 1


def test_sitting_on_floor_after_fall_is_not_false_alarm():
    acts = [("fall", 5.0, 6.0), ("bend", 6.0, 7.0), ("sit_floor", 7.0, 20.0), ("getting_up", 20.0, 22.0), ("walk", 22.0, 40.0)]
    fs = [{**f, "excluded": "", "tail": False} for f in falls(acts)]
    assert (fs[0]["valid"], fs[0]["up"], fs[0]["down"]) == (False, 6.0, 20.0)
    v = {"falls": fs, "unlabelled": [], "actions": acts}
    assert place(v, 15.0) == ("other_fall", 0) and place(v, 30.0) == ("false", "walk")


def test_knees_then_lying_is_valid_fall():
    acts = [("fall", 5.0, 6.0), ("bend", 6.0, 7.0), ("lie_down", 8.0, 13.0), ("getting_up", 13.0, 14.0)]
    f, = falls(acts)
    assert (f["valid"], f["up"]) == (True, 13.0) and "down" not in f
    acts[2] = ("lie_down", 10.0, 15.0)                      # между ними 3 с без разметки: что было — не знаем
    assert not falls(acts)[0]["valid"]


def test_training_labels_lying_after_fall_and_own_lying():
    """После падения — «на полу» (4), лёг сам — «не падает» (5), без разметки и у границ — 0."""
    import numpy as np
    from train_safer import own_lying, safer_masks
    acts = [("walk", 0.0, 5.0), ("fall", 5.0, 6.0), ("lie_down", 6.0, 8.0), ("getting_up", 8.0, 10.0), ("walk", 10.0, 15.0),
            ("lie_down", 15.0, 17.0), ("lying_down", 17.0, 25.0), ("getting_up", 25.0, 27.0)]
    m, own = safer_masks(acts, np.asarray([2.0, 4.9, 5.5, 7.0, 9.0, 12.0, 16.0, 20.0, 26.0, 40.0]))
    assert m.tolist() == [1, 0, 2, 4, 5, 1, 5, 5, 5, 0]
    assert own.tolist() == [False] * 6 + [True, True, False, False]
    assert own_lying(acts) == [(15.0, 25.0)]


def test_no_test_people_in_training_split():
    """FALL_V6.md, 9: человек SAFER — только в одной части; людей лабораторного теста в обучении и выборе нет."""
    import csv
    splits = Path(__file__).resolve().parents[1] / "data/splits"
    test = {r.split("_")[-1] for r in (splits / "safer_lab_records.txt").read_text(encoding="utf-8").split()}
    with (splits / "safer_train_people.csv").open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    roles = {}
    for r in rows:
        assert r["record"].endswith("_" + r["person"])
        roles.setdefault(r["person"], set()).add(r["role"])
    assert len(test) == 17 and len(roles) == 14
    assert not test & set(roles)
    assert all(len(x) == 1 for x in roles.values())
    assert roles["p017"] == roles["p024"] == {"excluded"}          # сверка 24.12: похож на тестового / лицо в маске
    used = {r.split("_")[-1] for r in (splits / "safer_train_records.txt").read_text(encoding="utf-8").split()}
    assert used == {p for p, x in roles.items() if x != {"excluded"}}
