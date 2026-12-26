"""Вещь появилась при нас — под охраной сразу; «подай ноут» — не кража. Синтетика без детектора."""
from __future__ import annotations

from test_objects_camera_guard import AT, OWNER, STRANGER, Scene

NEAR, AWAY, FAR = 330, 60, 905                                  # у вещи; ушёл в сторону; в кадре, но дальше своего роста


def scene(**kw):
    p = {"classes": ["laptop"], "min_conf": 0.15, "confirm_s": 2, "known_s": 60, "known_owner_s": 20, "same_look": 0.2,
         "appear_s": 10, "handover_s": 10, **kw}
    return Scene("object_taken", **p)


def put(s, leave=True):
    """Парта пустая, хозяин подошёл, ноутбук появился на парте уже стоящим (в руках его не видели)."""
    s.step(12, at=None).step(3, at=None, persons=[(OWNER, NEAR)]).step(4, persons=[(OWNER, NEAR)])
    return s.step(5) if leave else s


def test_quick_theft_is_caught():
    s = put(scene()).step(2, persons=[(STRANGER, NEAR)]).step(6, at=None, persons=[(STRANGER, AWAY)])
    assert len(s.events) == 1 and s.events[0].participants[0].track_id == STRANGER[0]


def test_without_new_mode_quick_theft_is_missed():
    s = put(scene(appear_s=0)).step(2, persons=[(STRANGER, NEAR)]).step(6, at=None, persons=[(STRANGER, AWAY)])
    assert not s.events


def test_owner_takes_it_back():
    s = put(scene()).step(2, persons=[(OWNER, NEAR)]).step(6, at=None, persons=[(OWNER, AWAY)])
    assert not s.events


def test_owner_back_with_new_track_id():
    again = (55, OWNER[1])
    s = put(scene()).step(2, persons=[(again, NEAR)]).step(6, at=None, persons=[(again, AWAY)])
    assert not s.events


def test_thing_was_there_but_detector_missed_it():
    """Ноутбук лежал всё время, детектор заметил его, только когда рядом кто-то прошёл: этот прохожий не хозяин."""
    s = scene().step(12, seen=False).step(2, seen=False, persons=[(OWNER, NEAR)]).step(3, persons=[(OWNER, NEAR)]).step(4)
    s.step(2, persons=[(STRANGER, NEAR)]).step(6, at=None, persons=[(STRANGER, AWAY)])
    assert not s.events


def test_just_started_camera_waits_a_minute():
    s = scene().step(1, at=None).step(4, persons=[(OWNER, NEAR)]).step(5)
    s.step(2, persons=[(STRANGER, NEAR)]).step(6, at=None, persons=[(STRANGER, AWAY)])
    assert not s.events


def test_friend_brings_it_to_owner():
    s = put(scene()).step(2, persons=[(OWNER, FAR), (STRANGER, NEAR)])
    s.step(3, at=None, persons=[(OWNER, FAR), (STRANGER, 600)]).step(15, at=None, persons=[(OWNER, FAR), (STRANGER, FAR - 60)])
    assert not s.events


def test_theft_while_owner_is_far_in_frame():
    s = put(scene()).step(2, persons=[(OWNER, FAR), (STRANGER, NEAR)]).step(5, at=None, persons=[(OWNER, FAR), (STRANGER, AWAY)])
    assert not s.events                                         # ждём, не донесёт ли
    s.step(10, at=None, persons=[(OWNER, FAR)])
    assert len(s.events) == 1 and "_obj" not in s.events[0].extra


def test_passing_by_the_owner_is_not_handover():
    s = put(scene()).step(2, persons=[(OWNER, FAR), (STRANGER, NEAR)]).step(3, at=None, persons=[(OWNER, FAR), (STRANGER, 600)])
    s.step(0.5, at=None, persons=[(OWNER, FAR), (STRANGER, FAR - 60)]).step(12, at=None, persons=[(OWNER, FAR)])
    assert len(s.events) == 1


def test_short_stop_with_a_bag_is_not_protected():
    """Остановился с вещью на пару секунд и пошёл дальше, а трекер сменил ему номер: не «кража»."""
    s = scene().step(12, at=None).step(1, at=None, persons=[(OWNER, NEAR)]).step(1, persons=[(OWNER, NEAR)]).step(2)
    s.step(1, persons=[(STRANGER, NEAR)]).step(6, at=None, persons=[(STRANGER, AWAY)])
    assert not s.events


def test_thing_cut_by_frame_edge_is_not_protected():
    s = scene().step(12, at=None).step(3, at=None, persons=[(OWNER, 180)])
    s.step(4, at=(0, 260), persons=[(OWNER, 180)]).step(6, at=(0, 260))
    assert not any(o.appeared for o in s.rule.watcher.objs.values())


def test_thing_moving_in_hand_is_not_protected():
    """Рамка почти на месте, а вещь в руке шевелится (сидящего человека детектор не видит)."""
    s = scene().step(12, at=None).step(2, at=None, persons=[(OWNER, NEAR)])
    for k in range(12):
        s.step(1, at=(AT[0] + 12 * (k % 2), AT[1] + 9 * (k % 2)))
    assert not any(o.appeared for o in s.rule.watcher.objs.values())


def test_theft_is_labelled_in_live_view_for_ten_seconds():
    from types import SimpleNamespace

    from vision.live.view import people, places
    from vision.analytics.tracker import Track
    s = put(scene()).step(2, persons=[(STRANGER, NEAR)])
    seen = lambda: SimpleNamespace(rules=[s.rule], ctx_size=(960, 540), poses={}, tracks=[  # noqa: E731
        Track(STRANGER[0], (0, 0, 96, 54), 0.9, 0), Track(OWNER[0], (0, 0, 96, 54), 0.9, 0)])
    assert places(seen()) == [] and [p["states"] for p in people(seen())] == [[], []]
    while not s.events:
        s.step(0.25, at=None, persons=[(STRANGER, AWAY)])
    got = {p["id"]: p["states"] for p in people(seen())}
    assert got == {STRANGER[0]: [{"model": "object_taken", "text": "Кража вещи", "level": "alarm"}], OWNER[0]: []}
    assert [(f["model"], f["text"], tuple(f["box"])) for f in places(seen())] == [("object_taken", "Кража вещи", s.events[0].bbox)]
    s.step(11, at=None)
    assert places(seen()) == [] and s.rule.phase_of(STRANGER[0]) is None and len(s.events) == 1


def test_label_follows_thief_who_got_a_new_track_id():
    s = put(scene()).step(2, persons=[(STRANGER, NEAR)])
    while not s.events:
        s.step(0.25, at=None, persons=[(STRANGER, AWAY)])
    s.step(0.5, at=None)                                        # трекер потерял вора
    again, other = (55, STRANGER[1]), (56, OWNER[1])
    s.step(0.25, at=None, persons=[(again, AWAY + 40), (other, FAR)])
    assert [s.rule.phase_of(i) for i in (STRANGER[0], 55, 56)] == [None, "taken", None]
    s.step(4, at=None).step(1, at=None, persons=[((57, STRANGER[1]), AWAY)])
    assert s.rule.phase_of(57) is None and len(s.events) == 1   # прошло больше 2 с — это уже другой человек


def test_repeat_pause_silences_events_but_not_the_label():
    s = scene(repeat_s=300)
    for _ in range(2):
        put(s).step(2, persons=[(STRANGER, NEAR)]).step(4, at=None, persons=[(STRANGER, AWAY)])
        assert len(s.events) == 1 and s.rule.places()
        s.step(12, at=None)
