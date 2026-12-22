"""TrackRepair: оборвавшийся трек лежащего продолжается (поиск подставляем сами), без GPU."""
import gc

import numpy as np
import pytest

from vision.analytics.tracker import Track
from vision.rules.fall_track import LyingFinder, SharedBatch, TrackRepair, crop_square, unrotate

STAND, LYING = (100.0, 100.0, 160.0, 280.0), (80.0, 220.0, 260.0, 280.0)
IMG = np.zeros((480, 640, 3), np.uint8)
KP = np.full((17, 3), 0.9, np.float32)


def feed(rep, t0, n, tracks, dt=0.125):
    out = []
    for i in range(n):
        out.append(rep.update(t0 + i * dt, tracks, {}, IMG))
    return out


def test_lost_track_continues_with_same_id():
    rep = TrackRepair(lambda im, box: [(LYING, 0.8, KP)])
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    out = feed(rep, 1.0, 16, [])
    found = [o for o in out if o]
    assert len(found) == 8                               # раз в 0.25 с при 8 кадр/с
    assert all(o[0][0].track_id == 7 and o[0][2] for o in found)


def test_not_found_gives_up():
    rep = TrackRepair(lambda im, box: [])
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    assert not any(feed(rep, 1.0, 80, []))
    assert rep.calls <= 9                                # 2 с поиска, дальше не ищем


def test_short_track_is_not_searched():
    rep = TrackRepair(lambda im, box: [(LYING, 0.8, KP)])
    feed(rep, 0.0, 2, [Track(7, STAND, 0.9, 0)])
    assert not any(feed(rep, 0.25, 16, []))


def test_other_person_is_not_taken():
    """Пропавшего заслонил другой человек: его рамку себе не берём."""
    rep = TrackRepair(lambda im, box: [(STAND, 0.9, KP)])
    other = Track(8, STAND, 0.9, 0)
    rep.update(0.0, [Track(7, STAND, 0.9, 0), other], {}, IMG)
    feed(rep, 0.1, 8, [Track(7, STAND, 0.9, 0), other])
    out = feed(rep, 1.2, 8, [other])
    assert all([t.track_id for t, _, _ in o] == [8] for o in out)


def test_new_id_inherits_history():
    rep = TrackRepair(None)
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    out = feed(rep, 1.5, 4, [Track(12, LYING, 0.6, 0)])
    assert {o[0][0].track_id for o in out} == {7}


def test_far_new_id_stays_new():
    rep = TrackRepair(None)
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    out = feed(rep, 1.5, 4, [Track(12, (400, 100, 460, 280), 0.9, 0)])
    assert {o[0][0].track_id for o in out} == {12}


def test_unrotate_matches_rot90():
    im = np.zeros((40, 70), np.uint8)
    im[12, 50] = 1                                       # x = 50, y = 12
    for k in (0, 1, 3):
        y, x = np.argwhere(np.rot90(im, k))[0]
        p = unrotate(np.array([[x + 0.5, y + 0.5]]), k, 70, 40)[0]
        assert np.allclose(p, (50.5, 12.5))


def test_crop_square_stays_inside():
    x1, y1, x2, y2 = crop_square((0, 0, 50, 100), 640, 480, 2.2)
    assert (x1, y1) == (0, 0) and x2 <= 640 and y2 <= 480


def test_all_lost_people_are_searched_in_one_run():
    class Finder:
        runs = []

        def many(self, im, boxes):
            self.runs.append(len(boxes))
            return [[(b, 0.8, KP)] for b in boxes]
    far = (400.0, 100.0, 460.0, 280.0)
    rep = TrackRepair(Finder())
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0), Track(8, far, 0.9, 0)])
    out = rep.update(1.0, [], {}, IMG)
    assert {t.track_id for t, _, _ in out} == {7, 8}
    assert Finder.runs == [2] and (rep.calls, rep.batches) == (2, 1)


def test_delayed_search_answers_on_next_frame():
    rep = TrackRepair(lambda im, box: [(LYING, 0.8, KP)], delay=True)
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    out = feed(rep, 1.0, 4, [])
    assert [len(o) for o in out] == [0, 1, 0, 1]
    assert out[1][0][0].track_id == 7 and out[1][0][2]


def test_delayed_answer_is_dropped_if_track_came_back():
    rep = TrackRepair(lambda im, box: [(LYING, 0.8, KP)], delay=True)
    feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
    rep.update(1.0, [], {}, IMG)
    out = rep.update(1.125, [Track(7, STAND, 0.9, 0)], {}, IMG)
    assert [(t.track_id, found) for t, _, found in out] == [(7, False)]


def test_worker_joins_jobs_and_passes_errors():
    from vision.rules.fall_track import _Worker

    def detect(ims):                                     # два поворота на кроп: номер кропа и поворота
        if ims.max() > 100:
            raise ValueError("плохой кроп")
        return [np.array([im.flat[0], k]) for im in ims for k in (0, 1)]
    w = _Worker(detect)
    a, b = w.submit(np.full((2, 2, 2, 3), 1)), w.submit(np.full((1, 2, 2, 3), 5))
    assert [x.tolist() for x in a.result(5)] == [[1, 0], [1, 1], [1, 0], [1, 1]]
    assert [x.tolist() for x in b.result(5)] == [[5, 0], [5, 1]]
    assert isinstance(w.submit(np.full((1, 2, 2, 3), 200)).exception(5), ValueError)
    assert len(w.submit(np.full((1, 2, 2, 3), 3)).result(5)) == 2


# ---------------- один прогон на все камеры ----------------

def rows(*v):
    return np.asarray(v, np.float32)[:, None]


class Net:
    """k ответов на строку: (строка, номер ответа). Строка > 100 — ошибка прогона."""

    def __init__(self, k=1):
        self.k, self.runs = k, []

    def __call__(self, x):
        self.runs.append(len(x))
        if x.max() > 100:
            raise ValueError("плохая заявка")
        return [(float(v[0]), k) for v in x for k in range(self.k)]


def test_shared_batch_counts_all_jobs_in_one_run():
    net = Net(k=2)
    b = SharedBatch(net)
    one, two = b.add(rows(1, 2)), b.add(rows(5))
    assert net.runs == []                                # считаем, только когда нужен ответ
    assert two.result() == [(5, 0), (5, 1)] and one.result() == [(1, 0), (1, 1), (2, 0), (2, 1)]
    assert net.runs == [3]


def test_shared_batch_is_cut_by_size_and_keeps_jobs_whole():
    net = Net()
    b = SharedBatch(net, max_items=4)
    jobs = [b.add(rows(*[i] * n)) for i, n in enumerate((3, 1, 2, 3, 6))]
    assert [len(j.result()) for j in jobs] == [3, 1, 2, 3, 6]
    assert all(v == i for i, j in enumerate(jobs) for v, _ in j.result())
    assert net.runs == [4, 2, 3, 6]


def test_shared_batch_error_belongs_to_one_job():
    net = Net()
    b = SharedBatch(net)
    good, bad, last = b.add(rows(1)), b.add(rows(200)), b.add(rows(3))
    assert good.result() == [(1, 0)] and last.result() == [(3, 0)]
    for _ in range(2):                                   # и повторный вопрос не считает заново
        with pytest.raises(ValueError):
            bad.result()
    assert net.runs == [3, 1, 1, 1]
    assert b.add(rows(4)).result() == [(4, 0)]           # следующий кадр считается как обычно


def test_shared_batch_drops_forgotten_job():
    net = Net()
    b = SharedBatch(net)
    lost, kept = b.add(rows(200)), b.add(rows(1))
    del lost
    gc.collect()
    assert kept.result() == [(1, 0)] and net.runs == [1]


class FakeFinder(LyingFinder):
    """Настоящие кропы и пересчёт координат, а сеть отвечает одним человеком посередине кропа без поворота."""

    def __init__(self, conf=0.25):
        self.scale, self.rotations, self.imgsz, self.conf = 2.2, (0, 1, 3), 384, conf
        self._key = ("тест", conf)

    def _detect(self, ims):
        RUNS.append(len(ims))
        d = np.concatenate([[150, 100, 230, 280, 0.8, 0], np.full(51, 190.0)]).astype(np.float32)[None]
        return [d if k == 0 else d[:0] for _ in ims for k in self.rotations]


RUNS: list[int] = []


@pytest.fixture
def runs(monkeypatch):
    monkeypatch.setattr(LyingFinder, "_shared", {})
    RUNS.clear()
    return RUNS


def flat(out):
    return [(t.track_id, tuple(t.bbox), t.conf, found, None if kp is None else kp.tolist()) for t, kp, found in out]


def test_begin_finish_equals_update_and_joins_cameras(runs):
    far = (400.0, 100.0, 460.0, 280.0)
    seen = [[Track(7, STAND, 0.9, 0)], [Track(7, STAND, 0.9, 0), Track(8, far, 0.9, 0)], [Track(3, far, 0.9, 0)]]
    alone, joint = ([TrackRepair(FakeFinder()) for _ in seen] for _ in range(2))
    found = 0
    for i in range(40):
        now, tracks = i * 0.125, [s if i < 8 or i > 30 else [] for s in seen]
        runs.clear()
        want = [flat(r.update(now, t, {}, IMG)) for r, t in zip(alone, tracks)]
        apart = list(runs)
        runs.clear()
        for r, t in zip(joint, tracks):
            r.begin(now, t, {}, IMG)
        assert not runs                                  # до первого finish модель не работает
        assert [flat(r.finish()) for r in joint] == want     # находки — на том же кадре
        assert runs == ([sum(apart)] if apart else [])
        found += sum(f for w in want for _, _, _, f, _ in w)
    assert found > 10
    assert [(r.calls, r.batches) for r in alone] == [(r.calls, r.batches) for r in joint]


def test_different_settings_are_not_mixed(runs):
    a, b = FakeFinder().ask(IMG, [STAND]), FakeFinder(conf=0.5).ask(IMG, [STAND])
    assert len(a()[0]) == len(b()[0]) == 1 and runs == [1, 1]


def test_reset_forgets_begun_search(runs):
    a, b = TrackRepair(FakeFinder()), TrackRepair(FakeFinder())
    for r in (a, b):
        feed(r, 0.0, 8, [Track(7, STAND, 0.9, 0)])
        r.begin(1.0, [], {}, IMG)
    a.reset()
    assert len(b.finish()) == 1 and runs == [1]          # кропа камеры a в прогоне нет
    with pytest.raises(RuntimeError):
        a.finish()


def test_begin_works_with_plain_function_and_delay():
    for delay, want in ((False, [1, 0, 1, 0]), (True, [0, 1, 0, 1])):
        rep = TrackRepair(lambda im, box: [(LYING, 0.8, KP)], delay=delay)
        feed(rep, 0.0, 8, [Track(7, STAND, 0.9, 0)])
        got = []
        for i in range(4):
            rep.begin(1.0 + i * 0.125, [], {}, IMG)
            got.append(len(rep.finish()))
        assert got == want
