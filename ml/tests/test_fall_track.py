"""TrackRepair: оборвавшийся трек лежащего продолжается (поиск подставляем сами), без GPU."""
import numpy as np

from vision.analytics.tracker import Track
from vision.rules.fall_track import TrackRepair, crop_square, unrotate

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
