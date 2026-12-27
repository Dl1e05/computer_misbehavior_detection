"""Датасет из работы: ролик тревоги + ответ оператора. Без видео, GPU и BE."""
import csv
import json
import time
from datetime import timedelta
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from test_feedback import T0, Answers, alarm, service
from test_pipeline_batch import frame, make
from vision.feedback import __main__ as cli
from vision.feedback.clips import build_dataset, split_of
from vision.feedback.labels import Decision
from vision.feedback.service import Verdict

FPS = 8


def picture(i):
    """Яркость кадра = номер: по ролику видно, какие кадры в него попали."""
    return np.full((90, 160, 3), i % 256, np.uint8)


def recorder(tmp_path, source=None, **cfg):
    return service(tmp_path, source, clips={"enabled": True, "cameras": ["cam-1"], "before_s": 2, "after_s": 1, **cfg})


def play(fb, seconds, alarms=(), cam="cam-1", start=0.0):
    """alarms: (секунда, event_id | None, тип)."""
    left = sorted(alarms, key=lambda a: a[0])
    for i in range(int(seconds * FPS)):
        t = start + i / FPS
        fb.clips.frame(cam, T0 + timedelta(seconds=t), picture(i))
        while left and left[0][0] <= t:
            _, eid, kind = left.pop(0)
            fb.record(alarm(kind=kind, t=t, cam=cam), eid, Verdict(), "m-1")
        fb.clips.step()
    fb.drain()
    fb.clips.write()


def frames_of(path):
    cap, out = cv2.VideoCapture(str(path)), []
    while True:
        ok, img = cap.read()
        if not ok:
            return out
        out.append(float(img.mean()))


@pytest.mark.parametrize("cfg", [{}, {"enabled": False, "cameras": ["cam-1"]}, {"enabled": True, "cameras": []}])
def test_no_video_unless_enabled_and_camera_named(tmp_path, cfg):
    fb = service(tmp_path, clips=cfg)
    assert fb.clips is None
    fb.record(alarm(kind="fire"), "e1", Verdict())
    fb.drain()
    assert not (tmp_path / "data/feedback/clips").exists()


def test_clip_has_seconds_before_and_after_alarm(tmp_path):
    fb = recorder(tmp_path)
    play(fb, 10, [(5.0, "e1", "fight")])
    got = frames_of(fb.clips.folder / "e1.mp4")
    assert len(got) == 3 * FPS + 1 and abs(got[0] - 24) < 4 and abs(got[-1] - 48) < 4            # 3-я … 6-я секунда
    m = json.loads((fb.clips.folder / "e1.json").read_text(encoding="utf-8"))
    assert (m["incident_type"], m["alarm_s"], m["fps"], len(m["times"])) == ("fight", 2.0, FPS, len(got))
    assert not list(fb.clips.folder.glob("*.part*"))


def test_other_camera_and_held_alarm_leave_no_video(tmp_path):
    fb = recorder(tmp_path)
    play(fb, 6, [(3.0, "x", "fall")], cam="cam-2")
    play(fb, 6, [(3.0, None, "fall")])
    assert not list(fb.clips.folder.iterdir()) and set(fb.clips._ring) == {"cam-1"}


def test_memory_keeps_only_last_seconds(tmp_path):
    fb = recorder(tmp_path)
    play(fb, 60)
    assert len(fb.clips._ring["cam-1"]) <= 4 * FPS + 1


def test_two_alarms_at_once_two_clips(tmp_path):
    fb = recorder(tmp_path)
    play(fb, 8, [(4.0, "a", "fight"), (4.5, "b", "fall")])
    assert {p.stem for p in fb.clips.folder.glob("*.mp4")} == {"a", "b"}


def test_camera_gone_or_node_stopped_clip_is_still_written(tmp_path):
    fb = recorder(tmp_path)
    play(fb, 4, [(3.8, "a", "fight")])
    assert not list(fb.clips.folder.glob("*.mp4"))
    fb.stop()
    assert (fb.clips.folder / "a.mp4").exists()


def test_answers_make_dataset(tmp_path, capsys):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/app.yaml").write_text(yaml.safe_dump({"feedback": {
        "storage": "data/feedback", "reference": "weights/feedback", "learn": ["fall"], "poll_s": 60}}), encoding="utf-8")
    src = Answers()
    fb = recorder(tmp_path, src)
    fb.clips.undecided_s = 1e12
    play(fb, 20, [(4, "real", "fight"), (9, "false", "fight"), (14, "open", "fire")])
    src.items = [Decision(True, "real"), Decision(False, "false")]
    fb.poll()
    assert cli.main(["dataset"], tmp_path) == 0
    text = capsys.readouterr().out
    assert "Драка: настоящих 1" in text and "Драка: ложных 1" in text and "ждут ответа: 1" in text
    rows = list(csv.DictReader((fb.clips.folder / "dataset.csv").open(encoding="utf-8")))
    assert {r["video_id"]: r["label"] for r in rows} == {"real": "positive", "false": "negative"}
    assert all((tmp_path / r["file"]).exists() for r in rows) and len({r["split"] for r in rows}) == 1


def test_same_day_never_in_both_parts():
    days = [split_of(T0.timestamp() + 86400 * d) for d in range(400)]
    assert 0.15 < days.count("test") / 400 < 0.35
    midnight = T0.timestamp() // 86400 * 86400
    assert all(len({split_of(midnight + 86400 * d + h * 3600) for h in range(24)}) == 1 for d in range(30))


def test_retention(tmp_path):
    fb = recorder(tmp_path, undecided_days=14)
    play(fb, 12, [(3, "real", "fight"), (6, "open", "fight"), (9, "gone", "fight")])
    fb.store.label([Decision(True, "real")], 1.0)
    rows = [r for r in fb.store.rows() if r["id"] != "gone"]
    left = lambda: {p.stem for p in fb.clips.folder.glob("*.mp4")}          # noqa: E731
    assert fb.clips.clean(rows, T0.timestamp() + 60) == 1 and left() == {"real", "open"}
    assert fb.clips.clean(rows, T0.timestamp() + 15 * 86400) == 1 and left() == {"real"}
    assert build_dataset(fb.clips.folder, rows, tmp_path)[1].total() == 1


def test_disk_limit(tmp_path):
    fb = recorder(tmp_path, max_gb=1e-9)
    play(fb, 12, [(3, "a", "fight"), (8, "b", "fight")])
    assert [p.stem for p in fb.clips.folder.glob("*.mp4")] == ["a"]


def test_slow_encoder_drops_frames_not_the_node(tmp_path):
    fb = recorder(tmp_path)
    t0 = time.perf_counter()
    for i in range(500):
        fb.clips.frame("cam-1", T0 + timedelta(seconds=i / FPS), picture(i))
    assert time.perf_counter() - t0 < 0.5 and fb.clips.dropped == 500 - 16


def test_threads_end_to_end(tmp_path):
    fb = recorder(tmp_path, poll_s=0.05).start()
    for i in range(8 * FPS):
        fb.clips.frame("cam-1", T0 + timedelta(seconds=i / FPS), picture(i))
        if i == 4 * FPS:
            fb.record(alarm(kind="fire", t=4.0), "e1", Verdict())
        time.sleep(0.004)
    end = time.monotonic() + 15
    while not (fb.clips.folder / "e1.mp4").exists() and time.monotonic() < end:
        time.sleep(0.02)
    fb.stop()
    assert len(frames_of(fb.clips.folder / "e1.mp4")) > 2 * FPS


def test_pipeline_gives_frames_to_recorder(tmp_path):
    p = make([], cams=("a",))
    p._emit_event = lambda rule, d: SimpleNamespace(event_id="e", incident_type="fall", model_version="m")
    p.feedback, seen = service(tmp_path), []
    p.process([frame("a")])                                                  # ролики выключены — работает как раньше
    p.feedback.clips = type("C", (), {"frame": lambda self, *a: seen.append(a[0]), "alarm": lambda self, m: None})()
    p.process([frame("a")])
    assert seen == ["a"]
