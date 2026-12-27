"""Конвейер пачкой: observe всех камер -> prepare(0) -> prepare(1) -> update; лица в отдельном потоке. Без видео и GPU."""
import threading
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.rules.base import Detection, Participant
from vision.runtime import pipeline as pl
from vision.sources.video_source import Frame

T0 = datetime(2026, 12, 22, 10, tzinfo=timezone.utc)
IMAGE = np.zeros((40, 60, 3), np.uint8)


class FakeRule:
    requires = {"persons"}

    def __init__(self, log, cid, name="r", incident="fall", fire=True):
        self.log, self.cid, self.name, self.incident_type, self.fire, self.seen = log, cid, name, incident, fire, []

    def prepare(self, ctx, stage):
        self.log.append((f"prepare{stage}", self.cid, self.name))
        self.seen.append(ctx)

    def update(self, ctx):
        self.log.append(("update", self.cid, self.name))
        self.seen.append(ctx)
        if not self.fire:
            return []
        return [Detection(self.incident_type, "detection", self.cid, ctx.ts, 0.9, [Participant(1, (0.1, 0.1, 0.5, 0.9), 0.9)])]

    def reset(self):
        self.log.append(("reset", self.cid, self.name))


class FakeCollector:
    """Стык с face/participants.py: ready / on_frame / on_event / reset / flush."""

    def __init__(self, log, cid):
        self.log, self.cid, self.done, self.late = log, cid, [], []

    def ready(self, wait=False):
        self.log.append(("ready", self.cid))
        got, self.done = self.done, []
        return got

    def on_frame(self, ts, image, tracks):
        self.log.append(("on_frame", self.cid))
        return []

    def on_event(self, d, event_id):
        self.log.append(("on_event", self.cid))

    def reset(self):
        self.log.append(("faces reset", self.cid))
        return []

    def flush(self):
        self.log.append(("flush", self.cid))
        return self.done + self.late


def make(log, cams=("a", "b"), rules=None, faces=False):
    p = object.__new__(pl.Pipeline)
    p.metrics, p.cams = pl.Metrics(), [{"id": c} for c in cams]
    p.detector = lambda images, classes: [np.array([[5, 5, 30, 35, 0.9, 0]], np.float32) for _ in images]
    p.det_classes, p.pose_cams, p.fire_cams, p.fire_model = (0,), set(), set(), None
    p.object_model, p.object_cams, p.object_trackers, p.object_names = None, set(), {}, {}

    def tracker(cid):
        def update(dets, image, session=None):
            log.append(("track", cid))
            return [Track(1, (5.0, 5.0, 30.0, 35.0), 0.9, 0)]
        return SimpleNamespace(update=update)
    p.trackers = {c: tracker(c) for c in cams}
    p.rules = rules or {c: [FakeRule(log, c)] for c in cams}
    p.collectors = {c: FakeCollector(log, c) for c in cams} if faces else {}
    p.face_pool, p.publisher, p._sessions, p.sent = None, None, {}, []
    p._emit_event = lambda rule, d: SimpleNamespace(event_id=f"{d.camera_id}-{rule.name}")
    p._emit_participants = lambda cid, msgs: p.sent.extend((cid, m) for m in msgs)
    return p


def frame(cid, i=0, session=1):
    return Frame(cid, T0 + timedelta(seconds=i / 8), IMAGE, i, session)


def test_all_cameras_prepare_before_any_update():
    log = []
    p = make(log)
    p.process([frame("a"), frame("b")])
    assert [x[:2] for x in log] == [("track", "a"), ("track", "b"), ("prepare0", "a"), ("prepare0", "b"),
                                    ("prepare1", "a"), ("prepare1", "b"), ("update", "a"), ("update", "b")]


def test_update_gets_the_same_context_object():
    p = make([])
    p.process([frame("a"), frame("b")])
    for c in "ab":
        seen = p.rules[c][0].seen
        assert len(seen) == 3 and all(x is seen[0] for x in seen) and seen[0].camera_id == c


def test_events_keep_order_of_cameras_and_rules():
    log = []
    p = make(log, rules={c: [FakeRule(log, c, "one"), FakeRule(log, c, "no", fire=False), FakeRule(log, c, "two")] for c in "ab"})
    outs = p.process([frame("b"), frame("a")])                     # порядок — как в пачке, не по имени камеры
    assert [[e.event_id for e in o.events] for o in outs] == [["b-one", "b-two"], ["a-one", "a-two"]]
    assert [o.frame.camera_id for o in outs] == ["b", "a"] and all(len(o.tracks) == 1 for o in outs)
    assert p.metrics.events == {"a": 2, "b": 2} and p.metrics.frames == {"a": 1, "b": 1}


def test_new_session_resets_before_prepare_and_only_that_camera():
    log = []
    p = make(log, faces=True)
    p.process([frame("a"), frame("b")])
    log.clear()
    p.process([frame("a", 1, session=2), frame("b", 1)])
    assert [x for x in log if "reset" in x[0]] == [("reset", "a", "r"), ("faces reset", "a")]
    assert log.index(("faces reset", "a")) < log.index(("on_frame", "a")) < log.index(("prepare0", "a", "r"))


def test_ready_faces_leave_even_without_frames():
    log = []
    p = make(log, faces=True)
    p.collectors["b"].done = ["лицо"]                              # камера b ушла в офлайн, а лицо досчиталось
    assert p.process([]) == [] and p.sent == [("b", "лицо")]
    assert p.process([]) == [] and len(p.sent) == 1                # второй раз не отправляем
    p.collectors["b"].done = ["ещё"]
    p.process([frame("a")])                                        # и когда кадры идут только с другой камеры
    assert p.sent[-1] == ("b", "ещё")


def test_face_job_starts_after_event_of_the_same_frame():
    log = []
    make(log, cams=("a",), faces=True).process([frame("a")])
    assert log.index(("on_frame", "a")) < log.index(("update", "a", "r")) < log.index(("on_event", "a"))


# ---------- поток лиц ----------

@pytest.fixture
def init_faces(monkeypatch):
    from vision.face.face_service import FaceService
    monkeypatch.setattr(FaceService, "from_config", classmethod(lambda cls, cfg: SimpleNamespace(model_version="v")))
    monkeypatch.setattr(pl, "ParticipantCollector", lambda *a, pool=None: SimpleNamespace(pool=pool))

    def build(threaded, incident="fight", enabled=True):
        p = object.__new__(pl.Pipeline)
        p.app, p.root = {"face": {}, "tracker": {}}, pl.Path(".")
        p.rules = {c: [SimpleNamespace(incident_type=incident)] for c in "ab"}
        p.status = SimpleNamespace(set_rule=lambda *a: None)
        p._init_faces(enabled, None, threaded)
        return p
    return build


def test_one_face_thread_for_all_cameras(init_faces):
    p = init_faces(True)
    assert p.face_pool is not None and p.face_pool._max_workers == 1
    assert all(c.pool is p.face_pool for c in p.collectors.values()) and len(p.collectors) == 2
    p.face_pool.shutdown()


def test_no_face_thread_when_not_needed(init_faces):
    p = init_faces(False)                                          # fast=True: порядок участников должен повторяться
    assert p.face_pool is None and all(c.pool is None for c in p.collectors.values()) and p.collectors
    assert init_faces(True, incident="fire").face_pool is None     # нет камер с лицами
    assert init_faces(True, enabled=False).face_pool is None


@pytest.mark.parametrize("fast", [True, False])
def test_fast_decides_whether_faces_get_a_thread(monkeypatch, fast):
    got = {}
    for name in ("_init_models", "_init_objects", "_init_publisher"):
        monkeypatch.setattr(pl.Pipeline, name, lambda self, *a: None)
    monkeypatch.setattr(pl.Pipeline, "_init_faces", lambda self, enabled, shared=None, threaded=False: got.update(t=threaded))
    pl.Pipeline({"tracker": {}}, [], {}, pl.Path("."), fast=fast)
    assert got["t"] is (not fast)


def test_close_waits_for_faces_then_stops_thread_then_publisher():
    from concurrent.futures import ThreadPoolExecutor
    log = []
    p = make(log, cams=("a",), faces=True)
    pool = p.face_pool = ThreadPoolExecutor(1)
    go = threading.Event()
    job = pool.submit(lambda: go.wait(5) and "лицо")
    p.collectors["a"].flush = lambda: [job.result(5)]              # flush() ждёт поток, как в настоящем сборщике

    def stop(flush_timeout):
        assert p.sent == [("a", "лицо")] and pool._shutdown        # к остановке publisher лицо отправлено, поток закрыт
        log.append("publisher")
    p.publisher = SimpleNamespace(stop=stop)
    threading.Timer(0.05, go.set).start()
    p.close()
    assert log == ["publisher"] and p.face_pool is None
    p.release()
    assert not (p.collectors or p.rules or p.trackers or p.sources)


def test_frames_do_not_wait_for_a_face_with_the_real_collector():
    from concurrent.futures import ThreadPoolExecutor

    from vision.face.participants import ParticipantCollector
    started, go = threading.Event(), threading.Event()

    def best_face(crops):
        started.set()
        assert go.wait(5)
        return SimpleNamespace(usable=False, reason="тест")
    p = make([], cams=("a",))
    p.face_pool = ThreadPoolExecutor(1)
    p.collectors = {"a": ParticipantCollector("a", SimpleNamespace(best_face=best_face, model_version="v"), None,
                                              after_s=0.0, pool=p.face_pool)}
    p.process([frame("a")])                                        # событие падения -> участник в очереди
    p.rules["a"][0].fire = False
    p.process([frame("a", 1)])                                     # лицо ушло в поток, кадр обработан
    assert started.wait(5) and not p.sent
    p.process([frame("a", 2)])
    assert not p.sent and p.metrics.frames["a"] == 3               # поиск ещё идёт, кадры не стоят
    go.set()
    p.close()
    assert [(cid, m.track_id, m.event_id) for cid, m in p.sent] == [("a", 1, "a-r")]
