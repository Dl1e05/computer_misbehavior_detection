"""Шаг 7: буфер кропов, качество лица, FaceService и приватность (лица только после подтверждения).

Почти всё — на заглушке InsightFace (без GPU и без чужих лиц). Один тест в конце гоняет
настоящую buffalo_l на образцах, которые идут в пакете insightface; пропускается, если модели нет.
"""
from __future__ import annotations

import gc
import pathlib
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.face.face_service import NO_USABLE_FACE, FaceService
from vision.face.participants import FACE_EVENTS, ParticipantCollector, is_face_event
from vision.face.quality import QualityParams, face_quality, frontality
from vision.face.storage import LocalSnapshotStorage, snapshot_key
from vision.face.track_buffer import TrackBuffer, upper_crop
from vision.rules.base import Detection, Participant

T0 = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
FPS = 8
SRC = pathlib.Path(__file__).resolve().parents[1] / "src"


def textured(h=480, w=640, seed=0):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


@dataclass
class FakeFace:
    bbox: tuple
    det_score: float = 0.9
    kps: tuple = ((30, 40), (70, 40), (50, 60), (35, 80), (65, 80))   # анфас
    normed_embedding: np.ndarray | None = None


class FakeApp:
    """Заглушка FaceAnalysis: лицо 80×100 в левом верхнем углу кропа, если кроп достаточно большой.
    Человек всегда один и тот же, вектор от кропа к кропу чуть дрожит."""

    def __init__(self, score=0.9, min_h=100):
        self.score, self.min_h, self.calls = score, min_h, 0

    def get(self, img):
        self.calls += 1
        if img.shape[0] < self.min_h:
            return []
        noise = np.random.default_rng(int(img.sum()) % 1000).normal(size=512)
        return [FakeFace((10, 0, 90, 100), self.score, normed_embedding=unit(person_vec(0) + 0.3 * noise))]


def unit(v):
    return (v / np.linalg.norm(v)).astype(np.float32)


def person_vec(i):
    return np.random.default_rng(10_000 + i).normal(size=512)


class ScriptApp:
    """На каждый кроп — заданный список (человек, x левого края лица, det_score)."""

    def __init__(self, script):
        self.script, self.i = script, 0

    def get(self, img):
        faces = self.script[self.i]
        self.i += 1
        return [FakeFace((x, 0, x + 80, 100), score, kps=tuple((x + a, b) for a, b in FakeFace.kps),
                         normed_embedding=unit(person_vec(who))) for who, x, score in faces]


def tracks(*items):
    return [Track(tid, tuple(map(float, bbox)), 0.9, 0) for tid, bbox in items]


def detection(incident, event, tids, ts=T0):
    return Detection(incident, event, "cam-01", ts, 0.8,
                     [Participant(t, (0.1, 0.1, 0.3, 0.9), 0.9) for t in tids])


def make_collector(tmp_path, app=None, after_s=2.0):
    service = FaceService(app or FakeApp())
    storage = LocalSnapshotStorage(tmp_path / "snapshots")
    return ParticipantCollector("cam-01", service, storage, TrackBuffer(keep_s=5, every_n=3), after_s), service


def stream(col, n_frames, start=0, people=((1, (100, 50, 220, 450)), (2, (400, 60, 520, 460))), on_frame_out=None):
    out = []
    img = textured()
    for i in range(start, start + n_frames):
        out += col.on_frame(T0 + timedelta(seconds=i / FPS), img, tracks(*people))
    return out


# ---------- TrackBuffer ----------

def test_upper_crop_is_top_of_bbox_and_a_copy():
    img = textured()
    c = upper_crop(img, (100, 100, 200, 300), upper_frac=0.5, pad=0.0)
    assert c.shape == (100, 100, 3)
    c[:] = 0
    assert img[100:200, 100:200].any()            # кадр не испорчен — у буфера своя копия


def test_buffer_every_n_keep_s_and_drop_lost():
    b = TrackBuffer(keep_s=5, every_n=3, lost_s=2)
    img = textured()
    for i in range(80):                            # 10 с при 8 кадр/с
        b.update(T0 + timedelta(seconds=i / FPS), img, tracks((1, (10, 10, 110, 310))))
    crops = b.take(1)
    assert 12 <= len(crops) <= 15                  # каждый 3-й кадр за последние ~5 с
    assert (crops[-1].ts - crops[0].ts).total_seconds() <= 5
    t_end = T0 + timedelta(seconds=80 / FPS)
    b.update(t_end + timedelta(seconds=2.5), img, [])   # трек пропал дольше lost_s
    assert b.take(1) == [] and len(b) == 0


# ---------- качество ----------

def test_quality_rejects_small_and_unsure():
    img = textured()
    qp = QualityParams()
    assert face_quality(FakeFace((0, 0, 40, 40)), img, qp)[1] == "too_small"
    assert face_quality(FakeFace((0, 0, 100, 100), det_score=0.4), img, qp)[1] == "low_det_score"
    q, why = face_quality(FakeFace((0, 0, 100, 100)), img, qp)
    assert why is None and 0 < q <= 1


def test_frontal_face_scores_higher_than_profile():
    front = ((30, 40), (70, 40), (50, 60), (35, 80), (65, 80))
    profile = ((30, 40), (50, 40), (58, 60), (35, 80), (55, 80))
    assert frontality(front) == pytest.approx(1.0)
    assert frontality(profile) < 0.3


# ---------- FaceService ----------

def test_best_face_gives_unit_512_vector_and_jpeg():
    s = FaceService(FakeApp())
    r = s.best_face([textured(200, 150, i) for i in range(5)])
    assert r.usable and r.embedding.shape == (512,)
    assert np.linalg.norm(r.embedding) == pytest.approx(1.0, abs=1e-5)
    assert r.jpeg[:2] == b"\xff\xd8"               # JPEG
    assert s.calls == 1


def test_no_face_gives_no_usable_face():
    s = FaceService(FakeApp(min_h=10_000))
    r = s.best_face([textured(200, 150)])
    assert r.quality == NO_USABLE_FACE and r.embedding is None and r.jpeg is None and r.reason == "no_face"
    assert FaceService(FakeApp()).best_face([]).reason == "no_crops"


def test_max_crops_limits_work():
    app = FakeApp()
    FaceService(app, max_crops=4).best_face([textured(200, 150, i) for i in range(30)])
    assert app.calls == 4


CROPS = [textured(200, 300, i) for i in range(6)]          # середина кропа — x = 150
OWN, SIDE = 110, 215                                       # лицо участника в середине, сосед у края


def test_neighbour_with_better_face_is_not_taken():
    """В драке лицо соседа бывает резче и крупнее — участником всё равно остаётся человек в середине рамки."""
    app = ScriptApp([[(1, OWN, 0.65), (2, SIDE, 0.99)]] * 3 + [[(1, OWN, 0.65)]] * 3)
    r = FaceService(app).best_face(CROPS)
    assert r.usable
    assert float(r.embedding @ unit(person_vec(1))) > 0.99
    assert abs(float(r.embedding @ unit(person_vec(2)))) < 0.3


def test_id_switch_takes_the_longer_person():
    app = ScriptApp([[(1, OWN, 0.8)]] * 5 + [[(2, OWN, 0.99)]])
    r = FaceService(app).best_face(CROPS)
    assert float(r.embedding @ unit(person_vec(1))) > 0.99 and r.used == 5


def test_two_equal_people_give_no_face_instead_of_a_guess():
    app = ScriptApp([[(1, OWN, 0.9)], [(2, OWN, 0.9)]] * 3)
    r = FaceService(app).best_face(CROPS)
    assert r.quality == NO_USABLE_FACE and r.reason == "mixed_faces" and r.embedding is None


def test_vector_is_mean_of_best_frames():
    app = FakeApp()
    single = FaceService(app, average_top=1).best_face(CROPS).embedding
    mean = FaceService(app, average_top=5).best_face(CROPS).embedding
    true = unit(person_vec(0))
    assert np.linalg.norm(mean) == pytest.approx(1.0, abs=1e-5)
    assert float(mean @ true) > float(single @ true)       # шум кадров усредняется


def test_lying_person_crop_is_whole_bbox_and_turned_face_is_found():
    img = textured()
    assert upper_crop(img, (100, 200, 400, 300), upper_frac=0.5, pad=0.0).shape == (100, 300, 3)

    class OnlyUpright(FakeApp):                            # лежащее лицо видно только в повёрнутом кропе
        def get(self, im):
            return super().get(im) if im.shape[0] > im.shape[1] else []

    assert FaceService(OnlyUpright()).best_face([textured(150, 300)]).usable
    assert not FaceService(OnlyUpright()).best_face([textured(150, 160)]).usable   # не лежит — не вертим


# ---------- приватность: лица только после подтверждения ----------

def test_privacy_plain_stream_no_face_calls(tmp_path):
    col, service = make_collector(tmp_path)
    assert stream(col, 200) == []
    assert service.calls == 0 and service.app.calls == 0
    assert not (tmp_path / "snapshots").exists()   # на диск ничего


@pytest.mark.parametrize("incident,event", [("fight", "suspicion"), ("fire", "detection"),
                                            ("unknown", "detection")])
def test_privacy_not_confirming_events_ignored(tmp_path, incident, event):
    col, service = make_collector(tmp_path)
    stream(col, 40)
    assert col.on_event(detection(incident, event, [1, 2], T0 + timedelta(seconds=5)), "ev-1") == 0
    stream(col, 40, start=40)
    assert col.flush() == []
    assert service.calls == 0 and service.app.calls == 0


def test_face_events_set_is_exactly_the_confirming_ones():
    assert FACE_EVENTS == {("zone_intrusion", "detection"), ("fall", "detection"), ("fight", "confirmation")}
    assert not is_face_event("fight", "suspicion")


@pytest.mark.parametrize("incident,event", sorted(FACE_EVENTS))
def test_confirmed_event_gives_participant_messages_after_delay(tmp_path, incident, event):
    col, service = make_collector(tmp_path, after_s=2.0)
    stream(col, 40)                                            # 5 с до события
    ts = T0 + timedelta(seconds=40 / FPS)
    assert col.on_event(detection(incident, event, [1], ts), "ev-42") == 1
    assert service.calls == 0                                  # лицо не тормозит тревогу
    msgs = stream(col, 8, start=40)                            # 1 с — ещё рано
    assert msgs == [] and col.pending == 1
    msgs = stream(col, 10, start=48)                           # прошло 2 с
    assert len(msgs) == 1 and col.pending == 0
    m = msgs[0]
    assert (m.event_id, m.track_id) == ("ev-42", 1)            # только участник события, не трек 2
    assert service.calls == 1
    assert len(m.embedding) == 512 and np.linalg.norm(m.embedding) == pytest.approx(1.0, abs=1e-4)
    assert m.embedding_model_version == "insightface-buffalo_l-1.0"
    assert 0 < m.snapshot_quality <= 1
    assert m.snapshot_ref == snapshot_key("cam-01", "ev-42", 1, ts) == "faces/cam-01/20261124/ev-42_1.jpg"
    assert (tmp_path / "snapshots" / m.snapshot_ref).read_bytes()[:2] == b"\xff\xd8"
    assert set(m.to_dict()) == {"event_id", "track_id", "snapshot_ref", "snapshot_quality",
                                "embedding", "embedding_model_version"}


def test_confirmed_event_without_face_sends_no_usable_face(tmp_path):
    col, service = make_collector(tmp_path, app=FakeApp(min_h=10_000))
    stream(col, 20)
    col.on_event(detection("fall", "detection", [2], T0 + timedelta(seconds=2.5)), "ev-7")
    msgs = stream(col, 30, start=20)
    assert len(msgs) == 1
    m = msgs[0]
    assert m.snapshot_quality == NO_USABLE_FACE and m.snapshot_ref is None and m.embedding is None
    assert not (tmp_path / "snapshots").exists()


def test_participant_seen_only_after_event_still_collected(tmp_path):
    """Человек появился в кадре только в момент события: кропы берутся из следующих 2 с."""
    col, service = make_collector(tmp_path)
    col.on_event(detection("zone_intrusion", "detection", [5], T0), "ev-9")
    msgs = stream(col, 20, people=((5, (100, 50, 220, 450)),))
    assert len(msgs) == 1 and msgs[0].embedding is not None


# ---------- лица в отдельном потоке ----------

WAIT_S = 10                                                    # предохранитель: тест падает, а не висит


class GatedApp(FakeApp):
    """Медленный поиск лиц: стоит, пока тест не откроет gate. bad — номера вызовов get, которые падают."""

    def __init__(self, bad=()):
        super().__init__()
        self.gate, self.started, self.bad = threading.Event(), threading.Event(), set(bad)
        self.threads, self.active, self.max_active = set(), 0, 0
        self.lock = threading.Lock()

    def get(self, img):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        self.threads.add(threading.get_ident())
        self.started.set()
        try:
            assert self.gate.wait(WAIT_S), "gate не открыли"
            if self.calls in self.bad:
                self.calls += 1
                raise RuntimeError("нет памяти на карте")
            return super().get(img)
        finally:
            with self.lock:
                self.active -= 1


@pytest.fixture
def pool():
    p = ThreadPoolExecutor(max_workers=1)
    yield p
    p.shutdown(wait=True)


def pooled(tmp_path, pool, app, camera="cam-01", max_crops=16):
    service = FaceService(app, max_crops=max_crops)
    return ParticipantCollector(camera, service, LocalSnapshotStorage(tmp_path / "snapshots"),
                                TrackBuffer(keep_s=5, every_n=3), 2.0, pool)


def drain(pool):
    """Дождаться, пока поток разберёт всё, что в него уже отдали."""
    pool.submit(lambda: None).result(WAIT_S)


def ids(msgs):
    return [(m.event_id, m.track_id) for m in msgs]


def test_pool_on_frame_does_not_wait_for_slow_faces(tmp_path, pool):
    app = GatedApp()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    assert col.on_event(detection("fall", "detection", [1], T0 + timedelta(seconds=5)), "ev-1") == 1
    assert stream(col, 40, start=40) == []                     # задача созрела, лицо ещё считается, кадры идут
    assert app.started.wait(WAIT_S) and col.pending == 1
    app.gate.set()
    drain(pool)
    msgs = stream(col, 1, start=80)                            # готовое отдаёт ближайший кадр
    assert ids(msgs) == [("ev-1", 1)] and msgs[0].embedding is not None
    assert col.pending == 0 and col.ready() == []
    assert threading.get_ident() not in app.threads


def test_pool_gives_the_same_messages_as_sync(tmp_path, pool):
    app = GatedApp()
    app.gate.set()
    sync, _ = make_collector(tmp_path)
    got = []
    for col in (sync, pooled(tmp_path, pool, app)):
        out = stream(col, 40)
        col.on_event(detection("fight", "confirmation", [2, 1], T0 + timedelta(seconds=5)), "ev-1")
        out += stream(col, 30, start=40) + col.flush()
        got.append([(m.to_dict(), m.camera_id, m.reason) for m in out])
    assert got[0] == got[1] and len(got[0]) == 2


def test_pool_keeps_message_order(tmp_path, pool):
    app = GatedApp()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    col.on_event(detection("fight", "confirmation", [2, 1], T0 + timedelta(seconds=5)), "ev-1")
    col.on_event(detection("fall", "detection", [1], T0 + timedelta(seconds=6)), "ev-2")
    assert stream(col, 40, start=40) == [] and col.pending == 3
    app.gate.set()
    drain(pool)
    assert ids(col.ready()) == [("ev-1", 2), ("ev-1", 1), ("ev-2", 1)]


def test_pool_flush_waits_for_running_and_collecting(tmp_path, pool):
    app = GatedApp()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    col.on_event(detection("fall", "detection", [1], T0 + timedelta(seconds=5)), "ev-1")
    stream(col, 20, start=40)                                  # ev-1 уже в потоке
    col.on_event(detection("fall", "detection", [2], T0 + timedelta(seconds=7.5)), "ev-2")   # ещё собирает кропы
    assert app.started.wait(WAIT_S) and col.pending == 2
    timer = threading.Timer(0.2, app.gate.set)
    timer.start()
    msgs = col.flush()
    timer.join()
    assert ids(msgs) == [("ev-1", 1), ("ev-2", 2)] and all(m.embedding for m in msgs)
    assert col.pending == 0 and col.flush() == []


def test_pool_reset_does_not_wait_and_loses_nothing(tmp_path, pool):
    app = GatedApp()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    col.on_event(detection("fall", "detection", [1, 2], T0 + timedelta(seconds=5)), "ev-1")
    assert col.reset() == []                                   # gate закрыт: ждал бы — тест бы упал
    assert len(col.buffer) == 0 and col.pending == 2
    app.gate.set()
    drain(pool)
    msgs = col.ready()
    assert ids(msgs) == [("ev-1", 1), ("ev-1", 2)] and all(m.embedding for m in msgs)


def test_pool_error_is_logged_and_does_not_stop_others(tmp_path, pool, caplog):
    app = GatedApp(bad=[0])                                    # падает первый же кроп первого участника
    app.gate.set()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    col.on_event(detection("fight", "confirmation", [1, 2], T0 + timedelta(seconds=5)), "ev-1")
    with caplog.at_level("ERROR", logger="faces"):
        bad, good = col.flush()
    assert (bad.track_id, bad.snapshot_quality, bad.embedding, bad.snapshot_ref) == (1, NO_USABLE_FACE, None, None)
    assert bad.reason == "error: RuntimeError"
    assert good.track_id == 2 and good.embedding is not None
    assert len(caplog.records) == 1 and "ev-1" in caplog.text and "нет памяти на карте" in caplog.text


def test_sync_error_is_raised_as_before(tmp_path):
    app = GatedApp(bad=[0])
    app.gate.set()
    col, _ = make_collector(tmp_path, app=app)
    stream(col, 40)
    col.on_event(detection("fall", "detection", [1], T0 + timedelta(seconds=5)), "ev-1")
    with pytest.raises(RuntimeError):
        col.flush()


def test_pool_shared_by_cameras_runs_one_search_at_a_time(tmp_path, pool):
    app = GatedApp()
    a, b = pooled(tmp_path, pool, app, "cam-01"), pooled(tmp_path, pool, app, "cam-02")
    for col in (a, b):
        stream(col, 40)
        col.on_event(detection("fall", "detection", [1, 2], T0 + timedelta(seconds=5)), f"ev-{col.camera_id}")
        col.reset()
    app.gate.set()
    assert ids(b.flush()) == [("ev-cam-02", 1), ("ev-cam-02", 2)]
    assert {m.camera_id for m in a.flush()} == {"cam-01"}      # камеры не путаются
    assert app.max_active == 1 and len(app.threads) == 1


def test_pool_privacy_only_confirmed_events_reach_the_thread(tmp_path, pool):
    app = GatedApp()
    app.gate.set()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    assert col.on_event(detection("fight", "suspicion", [1, 2], T0 + timedelta(seconds=5)), "ev-1") == 0
    stream(col, 40, start=40)
    assert col.flush() == [] and app.calls == 0 and not (tmp_path / "snapshots").exists()


def test_pool_crops_are_freed_after_the_search(tmp_path, pool):
    """Кропы людей живут не дольше обработки, даже если готовое сообщение ещё не забрали."""
    app = GatedApp()
    col = pooled(tmp_path, pool, app)
    stream(col, 40)
    col.on_event(detection("fall", "detection", [1], T0 + timedelta(seconds=5)), "ev-1")
    crops = [weakref.ref(c.image) for c in col.buffer.take(1)]
    col.reset()                                                # из буфера кропы ушли, держит только задача
    assert crops and all(r() is not None for r in crops)
    app.gate.set()
    drain(pool)
    gc.collect()
    assert col.pending == 1 and all(r() is None for r in crops)


def test_face_service_called_only_from_collector_and_enroll():
    """«Видно в коде»: best_face вызывается только в participants.py (enroll — свой метод)."""
    callers = [p.relative_to(SRC).as_posix() for p in SRC.rglob("*.py")
               if ".best_face(" in p.read_text(encoding="utf-8")]
    assert callers == ["vision/face/participants.py"]
    scripts = SRC.parent / "scripts"
    enroll_users = sorted(p.name for p in scripts.glob("*.py") if ".enroll(" in p.read_text(encoding="utf-8"))
    assert enroll_users == ["calibrate_faces.py", "enroll_faces.py"]   # только фото, не поток камеры
    assert not any(".enroll(" in p.read_text(encoding="utf-8") for p in SRC.rglob("*.py")
                   if p.name != "face_service.py")


def test_storage_is_write_only_and_stays_inside_root(tmp_path):
    st = LocalSnapshotStorage(tmp_path)
    assert st.put("faces/a.jpg", b"x") == "faces/a.jpg"
    assert not any(hasattr(st, m) for m in ("get", "read", "list", "delete"))
    with pytest.raises(ValueError):
        st.put("../escape.jpg", b"x")


# ---------- настоящая InsightFace (образцы из пакета insightface) ----------

def _buffalo_available() -> bool:
    return (pathlib.Path.home() / ".insightface" / "models" / "buffalo_l" / "w600k_r50.onnx").exists()


@pytest.mark.skipif(not _buffalo_available(), reason="нет модели buffalo_l")
def test_real_insightface_vector_shape_and_enroll_rules():
    import cv2
    from insightface.data import get_image

    service = FaceService.from_config({"det_size": 640})
    single = get_image("Tom_Hanks_54745")                     # образец из пакета insightface, 112×112
    single = cv2.copyMakeBorder(single, 100, 100, 100, 100, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    r = service.enroll(single)
    assert r.usable, r.reason
    assert r.embedding.shape == (512,) and np.linalg.norm(r.embedding) == pytest.approx(1.0, abs=1e-3)
    same = service.enroll(cv2.flip(single, 1))                # тот же человек, зеркально
    assert float(r.embedding @ same.embedding) > 0.5
    group = service.enroll(get_image("t1"))                   # групповое фото — для базы не годится
    assert group.quality == NO_USABLE_FACE and group.reason == "several_faces"
    assert service.enroll(get_image("t1"), pick="center").usable          # калибровка: лицо у центра
    assert service.enroll(np.zeros((480, 640, 3), np.uint8)).reason == "no_face"


def test_buffer_keeps_crops_of_hidden_person_until_lost_s():
    """Участника драки закрыли: его последние кропы живут lost_s после пропажи, потом стираются."""
    img = np.zeros((400, 400, 3), np.uint8)
    t0 = datetime(2026, 12, 24, tzinfo=timezone.utc)
    b = TrackBuffer(keep_s=5, every_n=1, lost_s=5)
    for i in range(9):
        b.update(t0 + timedelta(seconds=i), img, [Track(1, (100, 100, 200, 300), 0.9, 0)])
    assert len(b.take(1)) == 6                                   # 3..8 с
    b.update(t0 + timedelta(seconds=13), img, [])
    assert len(b.take(1)) == 6
    b.update(t0 + timedelta(seconds=13.5), img, [])
    assert b.take(1) == [] and len(b) == 0


def test_collector_uses_given_buffer():
    b = TrackBuffer(keep_s=5, lost_s=5)                          # пустой, len 0
    assert ParticipantCollector("cam-01", None, None, b).buffer is b


# ---------- сцепившиеся: лицо второго без лица первого (24.12) ----------

BOTH = [(0, 60, 0.9), (1, 160, 0.9)]                    # оба лица почти наравне


def test_known_face_of_other_participant_is_excluded():
    a, b = unit(person_vec(0)), unit(person_vec(1))
    assert FaceService(ScriptApp([BOTH] * 6)).best_face(CROPS[:6]).reason == "mixed_faces"
    r = FaceService(ScriptApp([BOTH] * 6)).best_face(CROPS[:6], others=[a])
    assert r.usable and float(r.embedding @ b) > 0.99
    only_other = FaceService(ScriptApp([[(0, 10, 0.9)]] * 6)).best_face(CROPS[:6], others=[a])
    assert not only_other.usable and only_other.embedding is None     # своего лица нет — чужое не отдаём


class _Service:
    """Участник 1 виден чисто; у участника 2 в кропах оба лица, пока не названо лицо первого."""
    model_version = "v"

    def __init__(self, first_ok=True):
        self.first_ok, self.asked = first_ok, []

    def best_face(self, images, others=()):
        others = list(others)
        self.asked.append(len(others))
        from vision.face.face_service import FaceResult
        if len(self.asked) == 1 and self.first_ok:
            return FaceResult(0.9, unit(person_vec(0)), b"jpg")
        return FaceResult(0.8, unit(person_vec(1)), b"jpg") if others else FaceResult(NO_USABLE_FACE, reason="mixed_faces")


@pytest.mark.parametrize("threaded", [False, True])
def test_participants_of_one_event_help_each_other(tmp_path, threaded):
    pool = ThreadPoolExecutor(1) if threaded else None
    col = ParticipantCollector("cam-01", _Service(), LocalSnapshotStorage(tmp_path), after_s=0.0, pool=pool)
    stream(col, 8)
    assert col.on_event(detection("fight", "confirmation", [1, 2]), "ev") == 2
    assert col.pending == 2
    out = col.flush()
    assert [m.track_id for m in out] == [1, 2] and col.pending == 0
    assert all(m.embedding for m in out) and col.service.asked == [0, 0, 1]


def test_other_events_do_not_help_and_unknown_stays_unknown(tmp_path):
    col = ParticipantCollector("cam-01", _Service(), LocalSnapshotStorage(tmp_path), after_s=0.0)
    stream(col, 8)
    col.on_event(detection("fight", "confirmation", [1]), "ev1")
    col.on_event(detection("fall", "detection", [2]), "ev2")
    assert [m.embedding is not None for m in col.flush()] == [True, False]     # разные события — разные люди не связаны
    col = ParticipantCollector("cam-01", _Service(first_ok=False), LocalSnapshotStorage(tmp_path), after_s=0.0)
    stream(col, 8)
    col.on_event(detection("fight", "confirmation", [1, 2]), "ev3")
    assert [m.reason for m in col.flush()] == ["mixed_faces"] * 2
