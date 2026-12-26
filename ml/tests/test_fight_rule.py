"""Драка на синтетических треках и скелетах — без видео и GPU."""
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from vision.analytics.fight_scorer import HeuristicFightScorer, find_groups, make_scorer
from vision.analytics.tracker import Track
from vision.rules import RULES, RuleContext, required_inputs

FPS = 8
T0 = datetime(2026, 11, 21, 12, 0, tzinfo=timezone.utc)
H = 300.0


def person(cx, arm_dx=0.0, arm_dy=0.0):
    """Рамка и скелет стоящего человека; руки смещены на (arm_dx, arm_dy) пикселей."""
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[:, 0], k[:, 1] = cx, 500
    for i, side in ((7, -1), (8, 1)):                 # локти
        k[i, :2] = (cx + side * 40 + arm_dx * 0.5, 450 + arm_dy * 0.5)
    for i, side in ((9, -1), (10, 1)):                # запястья
        k[i, :2] = (cx + side * 50 + arm_dx, 480 + arm_dy)
    return (cx - 50, 700 - H, cx + 50, 700), k


def scene(frames, **params):
    """frames: список кадров, кадр = {track_id: (cx, arm_dx, arm_dy)}. Возвращает события и правило."""
    r = RULES["fight"]("cam-01", params)
    events = []
    for i, people in enumerate(frames):
        tracks, poses = [], {}
        for tid, (cx, dx, dy) in people.items():
            box, k = person(cx, dx, dy)
            tracks.append(Track(tid, box, 0.9, 0))
            poses[tid] = k
        events += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / FPS), 1920, 1080,
                                       tracks, poses=poses))
    return events, r


def swing(i, amp=120):
    """Руки резко ходят туда-обратно каждый кадр (удары)."""
    return amp if i % 2 else -amp


def fighting(seconds, a=(500, 1), b=(600, 2)):
    n = round(seconds * FPS)
    return [{a[1]: (a[0], swing(i), 0), b[1]: (b[0], -swing(i), 0)} for i in range(n)]


def calm(seconds, a=(500, 1), b=(600, 2)):
    return [{a[1]: (a[0], 0, 0), b[1]: (b[0], 0, 0)} for _ in range(round(seconds * FPS))]


def test_groups_by_proximity():
    boxes = {1: (0, 0, 100, 300), 2: (150, 0, 250, 300), 3: (2000, 0, 2100, 300)}
    assert find_groups(boxes) == [[1, 2]]


def test_fight_gives_suspicion_then_confirmation_same_episode():
    ev, _ = scene(fighting(5))
    kinds = [e.event_type for e in ev]
    assert kinds == ["suspicion", "confirmation"]
    assert ev[0].episode_id == ev[1].episode_id
    assert ev[0].occurred_at < ev[1].occurred_at
    assert {p.track_id for p in ev[0].participants} == {1, 2}
    assert all(e.incident_type == "fight" for e in ev)


def test_standing_close_is_not_fight():
    assert scene(calm(10))[0] == []


def test_waving_alone_is_not_fight():
    frames = [{1: (500, swing(i), 0), 2: (1500, 0, 0)} for i in range(80)]   # второй далеко
    assert scene(frames)[0] == []


def test_two_far_apart_waving_is_not_fight():
    frames = [{1: (300, swing(i), 0), 2: (1500, swing(i), 0)} for i in range(80)]
    assert scene(frames)[0] == []


def test_slow_gestures_are_not_fight():
    # разговаривают и плавно жестикулируют: руки двигаются, но медленно
    frames = [{1: (500, 20 * np.sin(i / 4), 0), 2: (600, 20 * np.cos(i / 4), 0)} for i in range(80)]
    assert scene(frames)[0] == []


def test_short_scuffle_only_suspicion():
    # короткая толкотня: подозрение есть, подтверждения нет — дальше решает BE (10 с)
    ev, _ = scene(fighting(1.5) + calm(6))
    assert [e.event_type for e in ev] == ["suspicion"]


def test_new_episode_after_calm_period():
    ev, _ = scene(fighting(4) + calm(6) + fighting(4))
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[0].episode_id != ev[2].episode_id


def test_one_suspicion_per_episode_during_long_fight():
    ev, _ = scene(fighting(20))
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]


def test_two_separate_fights_two_episodes():
    frames = [{**f1, **f2} for f1, f2 in zip(fighting(5), fighting(5, a=(1400, 3), b=(1500, 4)))]
    ev, _ = scene(frames)
    assert len({e.episode_id for e in ev}) == 2
    assert sorted(e.event_type for e in ev) == ["confirmation", "confirmation", "suspicion", "suspicion"]


def test_thresholds_in_seconds():
    global FPS
    for fps in (4, 16):
        old, FPS = FPS, fps
        try:
            assert [e.event_type for e in scene(fighting(5))[0]] == ["suspicion", "confirmation"]
        finally:
            FPS = old


def test_phase_and_reset():
    _, r = scene(fighting(5))
    assert r.phase_of(1) == "confirmation"
    r.reset()
    assert r.phase_of(1) is None


def test_phase_waits_for_stage2_and_silent_repeat_is_not_a_fight():
    assert staged(fighting(8), [0.1], suspect2_thr=0.5)[1].phase_of(1) is None
    assert staged(fighting(8), [0.6], suspect2_thr=0.5)[1].phase_of(1) == "suspicion"
    ev, r = scene(fighting(4) + calm(8) + fighting(4), repeat_s=300)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] and r.phase_of(1) == "suspicion"


def test_scorer_is_pluggable():
    assert isinstance(make_scorer("heuristic"), HeuristicFightScorer)
    with pytest.raises(ValueError):
        make_scorer("no_such_scorer")
    assert required_inputs([RULES["fight"]("cam-01", {})]) == {"persons", "poses"}


def test_walking_together_toward_camera_is_not_fight():
    # двое идут рядом: всё тело (и руки вместе с ним) быстро смещается и растёт — это не драка
    r = RULES["fight"]("cam-01", {})
    ev = []
    for i in range(80):
        tracks, poses = [], {}
        for tid, cx in ((1, 500), (2, 600)):
            box, k = person(cx + i * 40, 0, 0)            # 40 px/кадр = ~1 рост/с вбок
            scale = 1 + i * 0.02                           # приближается к камере
            k = k.copy()
            k[:, :2] = (k[:, :2] - [cx, 700]) * scale + [cx + i * 40, 700]
            x1, y1, x2, y2 = box
            box = (cx + i * 40 - 50 * scale, 700 - H * scale, cx + i * 40 + 50 * scale, 700)
            tracks.append(Track(tid, box, 0.9, 0))
            poses[tid] = k
        ev += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / FPS), 4000, 1080,
                                   tracks, poses=poses))
    assert ev == []


class _Stage2:
    """Ступень 2 с заданными оценками по порядку вызовов (последняя повторяется)."""
    needs_images = False

    def __init__(self, seq):
        self.seq, self.calls = list(seq), 0

    def score(self, window, group, window_s=None):
        s = self.seq[min(self.calls, len(self.seq) - 1)]
        self.calls += 1
        return s


def staged(frames, seq, **params):
    """Как scene(), но со ступенью 2-заглушкой (V9: suspect2_thr)."""
    r = RULES["fight"]("cam-01", {"confirm_thr": 0.9, **params})
    r.confirm_scorer = _Stage2(seq)
    events = []
    for i, people in enumerate(frames):
        tracks, poses = [], {}
        for tid, (cx, dx, dy) in people.items():
            box, k = person(cx, dx, dy)
            tracks.append(Track(tid, box, 0.9, 0))
            poses[tid] = k
        events += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / FPS), 1920, 1080,
                                       tracks, poses=poses))
    return events, r


def test_suspect2_off_keeps_old_behaviour():
    ev, _ = staged(fighting(5), [0.1])
    assert [e.event_type for e in ev] == ["suspicion"]          # 1.0.0: подозрение сразу, ступень 2 молчит


def test_suspect2_silences_suspicion_when_stage2_disagrees():
    ev, r = staged(fighting(8), [0.1], suspect2_thr=0.5)
    assert ev == []
    assert r.confirm_scorer.calls >= 5                          # эпизод жил и проверялся как обычно


def test_suspect2_sends_suspicion_when_stage2_agrees():
    ev, _ = staged(fighting(8), [0.2, 0.6, 0.6], suspect2_thr=0.5)
    assert [e.event_type for e in ev] == ["suspicion"]
    assert ev[0].occurred_at > T0                               # не на первом вызове, а когда ступень 2 >= 0.5


def test_suspect2_suspicion_always_before_confirmation():
    ev, _ = staged(fighting(8), [0.95], suspect2_thr=0.99)       # подтверждение без «согласия» на подозрение
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]
    assert ev[0].episode_id == ev[1].episode_id
    assert ev[0].occurred_at == ev[1].occurred_at


def test_suspect2_does_not_change_confirmation_time():
    a, _ = staged(fighting(8), [0.3, 0.3, 0.95])
    b, _ = staged(fighting(8), [0.3, 0.3, 0.95], suspect2_thr=0.5)
    conf = lambda ev: [e.occurred_at for e in ev if e.event_type == "confirmation"]  # noqa: E731
    assert conf(a) == conf(b) and len(conf(a)) == 1


# --- merge_s (V9, 20.12): повторные эпизоды одной драки — без новых тревог ---

def test_merge_off_keeps_old_behaviour():
    ev, _ = scene(fighting(4) + calm(6) + fighting(4), merge_s=0)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2


def test_merge_same_people_after_short_pause_one_alarm():
    ev, r = scene(fighting(4) + calm(6) + fighting(4), merge_s=30)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]
    first, _ = scene(fighting(4), merge_s=30)
    assert [e.occurred_at for e in ev] == [e.occurred_at for e in first]     # первое подтверждение и его время те же


def test_merge_new_track_ids_same_place_one_alarm():
    # камера сдвинулась / трекер сменил ID: те же люди на том же месте с новыми номерами
    ev, _ = scene(fighting(4) + calm(6) + fighting(4, a=(520, 5), b=(620, 6)), merge_s=30)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]


def test_merge_different_place_is_new_fight():
    ev, _ = scene(fighting(4) + calm(6) + fighting(4, a=(1400, 3), b=(1500, 4)), merge_s=30)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[0].episode_id != ev[2].episode_id


def test_merge_two_fights_at_once_in_different_places():
    frames = [{**f1, **f2} for f1, f2 in zip(fighting(5), fighting(5, a=(1400, 3), b=(1500, 4)))]
    ev, _ = scene(frames, merge_s=30)
    assert sorted(e.event_type for e in ev) == ["confirmation"] * 2 + ["suspicion"] * 2
    assert len({e.episode_id for e in ev}) == 2


def test_merge_pause_longer_than_merge_s_is_new_alarm():
    ev, _ = scene(fighting(4) + calm(12) + fighting(4), merge_s=5)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[0].episode_id != ev[2].episode_id


def test_merge_needs_confirmation_first():
    # короткая толкотня без подтверждения, потом драка тех же людей: подтверждение должно прийти
    ev, _ = scene(fighting(1.5) + calm(6) + fighting(4), merge_s=30)
    assert [e.event_type for e in ev] == ["suspicion", "suspicion", "confirmation"]


def test_merge_with_stage2_no_new_events_and_no_stage2_calls():
    ev, r = staged(fighting(4) + calm(6) + fighting(4), [0.95], suspect2_thr=0.6, merge_s=30)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]
    calls = r.confirm_scorer.calls
    assert calls == 1                                            # склеенный эпизод уже подтверждён — ступень 2 молчит


def test_merge_repeats_do_not_extend_window():
    # драка, пауза, повтор (склеен), пауза, ещё повтор: окно считается от подтверждённого эпизода, а не от повторов
    frames = fighting(4) + calm(6) + fighting(4) + calm(6) + fighting(4)
    ev, _ = scene(frames, merge_s=12)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[0].episode_id != ev[2].episode_id


# --- repeat_s (21.12): после тревоги камера молчит repeat_s секунд — демо-ролики по кругу ---

def test_repeat_off_keeps_old_behaviour():
    ev, _ = scene(fighting(4) + calm(6) + fighting(4, a=(1400, 3), b=(1500, 4)), repeat_s=0)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2


def test_repeat_silences_new_fight_anywhere_on_camera():
    # другое место и другие люди — без repeat_s это новая драка (test_merge_different_place_is_new_fight)
    ev, _ = scene(fighting(4) + calm(6) + fighting(4, a=(1400, 3), b=(1500, 4)), merge_s=30, repeat_s=60)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"]


def test_repeat_alarm_again_after_repeat_s():
    ev, _ = scene(fighting(4) + calm(12) + fighting(4, a=(1400, 3), b=(1500, 4)), repeat_s=8)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[0].episode_id != ev[2].episode_id


def test_repeat_counts_from_confirmation_not_from_repeats():
    # повторы в окне молчат и окно не продлевают: третья драка — через 20 с после первой — снова тревога
    frames = fighting(4) + calm(6) + fighting(4, a=(1400, 3), b=(1500, 4)) + calm(6) + fighting(4, a=(900, 7), b=(1000, 8))
    ev, _ = scene(frames, repeat_s=12)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2


def test_repeat_survives_reset():
    ev, r = scene(fighting(4), repeat_s=60)
    r.reset()                                   # переподключение камеры — не повод для новой тревоги
    assert r._last_alarm is not None


def test_repeat_needs_confirmation_first():
    # подозрение без подтверждения окно не открывает
    ev, _ = scene(fighting(1.5) + calm(6) + fighting(4, a=(1400, 3), b=(1500, 4)), repeat_s=60)
    assert [e.event_type for e in ev] == ["suspicion", "suspicion", "confirmation"]


def test_repeat_silences_episode_opened_before_the_alarm():
    # две драки сразу в разных местах: вторая началась до первой тревоги, но в тихие минуты молчит и она
    a, b = fighting(8), fighting(8, a=(1400, 3), b=(1500, 4))
    frames = [x if i < 0.5 * FPS else {**x, **y} for i, (x, y) in enumerate(zip(a, b))]
    count = lambda ev: [e.event_type for e in ev].count("confirmation")
    assert count(scene(frames, repeat_s=0)[0]) == 2
    ev, r = scene(frames, repeat_s=60)
    assert count(ev) == 1 and len(r._episodes) == 2


# --- partner_s (24.12): сцепились, один закрыл другого — в участники идут оба ---

def clinch(hidden_s, near=560, extra=None):
    """2 с стоят вплотную, потом второго не видно hidden_s секунд, и только тогда первый «дерётся»."""
    extra = extra or {}
    n = round(hidden_s * FPS)
    return ([{1: (500, 0, 0), 2: (near, 0, 0), **extra} for _ in range(2 * FPS)]
            + [{1: (500, 0, 0), **extra} for _ in range(n)])


class _From:
    """Ступень 1: группа с человеком 1 «дерётся», начиная с заданного момента."""
    needs_images = False

    def __init__(self, start):
        self.start = T0 + timedelta(seconds=start)

    def score(self, window, group, window_s=None):
        return 0.95 if 1 in group and window[-1].ts >= self.start else 0.0


def alarm_people(frames, start, **params):
    r = RULES["fight"]("cam-01", {"solo": True, "confirm_s": 0.0, **params})
    r.scorer = _From(start)
    ev = []
    for i, people in enumerate(frames):
        tracks = [Track(t, person(cx)[0], 0.9, 0) for t, (cx, _, _) in people.items()]
        ev += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / FPS), 1920, 1080, tracks, poses={}))
    return [(e.event_type, e.occurred_at, [p.track_id for p in e.participants]) for e in ev]


def test_partner_off_keeps_old_behaviour():
    assert [p for _, _, p in alarm_people(clinch(4), 5)] == [[1], [1]]


def test_partner_hidden_in_clinch_is_participant():
    old, new = alarm_people(clinch(4), 5), alarm_people(clinch(4), 5, partner_s=5)
    assert [p for _, _, p in new] == [[1, 2], [1, 2]]
    assert [e[:2] for e in new] == [e[:2] for e in old]          # сами тревоги и их время те же


def test_partner_gone_too_long_is_not_participant():
    assert [p for _, _, p in alarm_people(clinch(8), 9.5, partner_s=5)] == [[1], [1]]


def test_partner_must_have_overlapped():
    """Стоял рядом (группа есть), но рамки не перекрывались: просто ушёл."""
    assert [p for _, _, p in alarm_people(clinch(4, near=650), 5, partner_s=5)] == [[1], [1]]


def test_partner_is_not_the_same_person_under_new_id():
    """Трекер сменил номер: 7 и 1 никогда не были в кадре вместе — это один человек."""
    frames = [{7: (500, 0, 0)}] * (2 * FPS) + [{1: (500, 0, 0)}] * (3 * FPS)
    assert [p for _, _, p in alarm_people(frames, 4, partner_s=5)] == [[1], [1]]


def test_partner_not_added_when_both_are_seen():
    """Дерутся двое видимых; третий, пропавший рядом, в участники не идёт."""
    frames = [{1: (500, 0, 0), 2: (560, 0, 0), 3: (450, 0, 0)}] * FPS + [{1: (500, 0, 0), 2: (560, 0, 0)}] * (3 * FPS)
    assert [p for _, _, p in alarm_people(frames, 3, partner_s=5)] == [[1, 2], [1, 2]]


def test_partner_forgotten_after_reset():
    r = RULES["fight"]("cam-01", {"solo": True, "partner_s": 5})
    r.update(RuleContext("cam-01", T0, 1920, 1080, [Track(1, person(500)[0], 0.9, 0), Track(2, person(560)[0], 0.9, 0)], poses={}))
    assert r._seen
    r.reset()
    assert not r._seen


# --- scan_pairs (FIGHT_SCAN_PAIRS.md): ступень 2 раз в секунду смотрит близкие пары, даже если ступень 1 молчит ---

SCAN = {"scan_every_s": 1, "scan_groups": 2, "scan_pairs": True, "suspect_thr": 2.0}     # ступень 1 молчит всегда
ALONE = [{1: (500, 0, 0)}]


def test_scan_pairs_off_stage2_not_asked():
    ev, r = staged(calm(4), [1.0], suspect_thr=2.0)
    assert ev == [] and r.confirm_scorer.calls == 0


def test_scan_pairs_finds_fight_stage1_missed():
    ev, r = staged(calm(4), [0.1, 0.95], **SCAN, merge_s=15, repeat_s=300)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] and ev[0].episode_id == ev[1].episode_id
    assert [p.track_id for p in ev[1].participants] == [1, 2]
    assert r.confirm_scorer.calls == 2                       # после тревоги камера молчит — ступень 2 не тратим


def test_scan_pairs_asks_once_a_second_and_keeps_silent_below_thr():
    ev, r = staged(calm(4), [0.8], **SCAN)
    assert ev == [] and r.confirm_scorer.calls == 4


def test_scan_pairs_skips_loners():
    ev, r = staged(ALONE * (4 * FPS), [1.0], **SCAN, solo=True)
    assert ev == [] and r.confirm_scorer.calls == 0


def test_scan_pairs_leaves_open_episode_to_stage2_of_the_episode():
    """Эпизод уже открыт ступенью 1: сканирование его не проверяет второй раз."""
    on = staged(fighting(5), [0.1], scan_every_s=1, scan_pairs=True)[1].confirm_scorer.calls
    off = staged(fighting(5), [0.1])[1].confirm_scorer.calls
    assert off and on - off <= 2                              # разница — до открытия эпизода


def test_scan_pairs_long_fight_alarms():
    """Ступень 1 молчит всю драку. Рабочие настройки (repeat_s 300) — одна тревога; без repeat_s — ещё одна после merge_s."""
    kinds = lambda **p: [e.event_type for e in staged(calm(18), [0.95], **SCAN, merge_s=15, **p)[0]]  # noqa: E731
    assert kinds(repeat_s=300) == ["suspicion", "confirmation"]
    assert kinds() == ["suspicion", "confirmation"] * 2


# suspect_repeat_s: неподтверждённые подозрения не чаще раза в N секунд, подтверждённые драки не страдают

TWO = fighting(6) + calm(10) + fighting(6, a=(1200, 3), b=(1300, 4))


class _Stage2ByPair:
    """Ступень 2: своя оценка для первой пары (люди 1, 2) и второй (3, 4)."""
    needs_images = False

    def __init__(self, first, second):
        self.first, self.second = first, second

    def score(self, window, group, window_s=None):
        return self.second if set(group) & {3, 4} else self.first


def two_fights(first, second, **params):
    r = RULES["fight"]("cam-01", {"confirm_thr": 0.9, "suspect2_thr": 0.5, **params})
    r.confirm_scorer = _Stage2ByPair(first, second)
    ev = []
    for i, people in enumerate(TWO):
        got = {tid: person(*p) for tid, p in people.items()}
        ev += r.update(RuleContext("cam-01", T0 + timedelta(seconds=i / FPS), 1920, 1080,
                                   [Track(tid, b, 0.9, 0) for tid, (b, _) in got.items()],
                                   poses={tid: k for tid, (_, k) in got.items()}))
    return ev


def test_suspect_repeat_off_keeps_old_behaviour():
    assert [e.event_type for e in two_fights(0.6, 0.6)] == ["suspicion", "suspicion"]


def test_suspect_repeat_silences_second_lone_suspicion():
    assert [e.event_type for e in two_fights(0.6, 0.6, suspect_repeat_s=300)] == ["suspicion"]


def test_suspect_repeat_sends_again_after_pause():
    assert [e.event_type for e in two_fights(0.6, 0.6, suspect_repeat_s=10)] == ["suspicion", "suspicion"]


def test_suspect_repeat_never_delays_confirmed_fight():
    old, new = two_fights(0.6, 0.95), two_fights(0.6, 0.95, suspect_repeat_s=300)
    assert [e.event_type for e in new] == ["suspicion", "suspicion", "confirmation"]
    assert new[1].episode_id == new[2].episode_id != new[0].episode_id
    conf = lambda ev: [e.occurred_at for e in ev if e.event_type == "confirmation"]  # noqa: E731
    assert conf(old) == conf(new)


def test_suspect_repeat_without_stage2_confirmation_has_its_suspicion():
    ev, _ = scene(TWO, suspect_repeat_s=300)
    assert [e.event_type for e in ev] == ["suspicion", "confirmation"] * 2
    assert ev[2].episode_id == ev[3].episode_id


def test_suspect_repeat_survives_reset():
    r = RULES["fight"]("cam-01", {"suspect_repeat_s": 300})
    r._last_suspicion = T0
    r.reset()
    assert r._hushed(T0 + timedelta(seconds=299)) and not r._hushed(T0 + timedelta(seconds=301))
