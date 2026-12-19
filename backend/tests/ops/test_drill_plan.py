"""What the load drill sends (T-NFR-01, T-NFR-02)."""

import json
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

import pytest

from app.domain.event import EventType
from app.domain.incident import IncidentType
from app.mqtt.events import EventLimits, MlEvent, parse_event
from app.ops.drill_plan import (
    CONFIRM_AFTER,
    REPEAT_AFTER,
    REPEAT_WINDOW,
    DrillCamera,
    Step,
    event_id,
    payload,
    plan,
    shortest_every,
)

NOW = datetime(2026, 12, 19, 10, 0, tzinfo=UTC)
ZONE = str(uuid.uuid4())
CAMERAS = [
    DrillCamera("cam-01", zone_id=ZONE, zone_version=3),
    DrillCamera("cam-02"),
    DrillCamera("cam-03"),
    DrillCamera("cam-04"),
]
RUN = "a1b2c3d4"


def steps(seconds: float = 600, every: float = 25) -> list[Step]:
    return plan(CAMERAS, run_id=RUN, seconds=seconds, every=every)


def parsed(step: Step) -> MlEvent:
    raw = json.dumps(payload(step, run_id=RUN, now=NOW)).encode()
    event = parse_event(raw, EventLimits(received_at=NOW, max_future=timedelta(0)))
    assert isinstance(event, MlEvent), event
    return event


def test_every_event_meets_the_contract() -> None:
    for step in steps():
        event = parsed(step)
        assert step.topic == f"videoanalytics/v1/cameras/{event.camera_id}/events"
        assert event.event_type is step.event_type
        assert event.incident_type is step.incident_type
        assert event.run_id == RUN
        assert event.event_id == event_id(RUN, step.number)
        assert event.occurred_at < NOW


def test_each_type_carries_what_it_needs() -> None:
    by_type = {step.incident_type: parsed(step) for step in steps()}
    fire = by_type[IncidentType.FIRE]
    assert fire.bbox is not None and fire.participants == []
    zone = by_type[IncidentType.ZONE_INTRUSION]
    assert (zone.zone_id, zone.zone_version) == (ZONE, 3)
    for kind in (IncidentType.FALL, IncidentType.FIGHT):
        assert len(by_type[kind].participants) == 1
    assert by_type[IncidentType.FIGHT].episode_id is not None


def test_event_ids_are_v4_unique_and_follow_from_the_run() -> None:
    ids = [event_id(RUN, number) for number in range(1000)]
    assert len(set(ids)) == 1000
    assert all(found.version == 4 for found in ids)
    assert event_id(RUN, 7) == event_id(RUN, 7)
    assert event_id("other", 7) != event_id(RUN, 7)


def test_events_go_out_in_order_and_are_numbered() -> None:
    planned = steps()
    assert [step.number for step in planned] == list(range(len(planned)))
    assert [step.at for step in planned] == sorted(step.at for step in planned)


def test_cameras_take_turns_through_their_types() -> None:
    alarms = [step for step in steps(seconds=300) if step.alarm]
    first: dict[str, float] = {}
    kinds: defaultdict[str, list[IncidentType]] = defaultdict(list)
    for step in alarms:
        first.setdefault(step.camera.code, step.at)
        kinds[step.camera.code].append(step.incident_type)
    # Spread over one interval, a quarter each.
    assert sorted(first.values()) == [0, 6.25, 12.5, 18.75]
    assert kinds["cam-01"][:5] == [
        IncidentType.FALL,
        IncidentType.FIRE,
        IncidentType.FIGHT,
        IncidentType.ZONE_INTRUSION,
        IncidentType.FALL,
    ]
    # No zone: no zone intrusion.
    assert IncidentType.ZONE_INTRUSION not in kinds["cam-02"]


def test_every_incident_makes_one_alarm() -> None:
    planned = steps()
    starts = [step for step in planned if step.event_type is not EventType.CONFIRMATION]
    repeats = [
        step
        for step in planned
        if step.event_type is EventType.DETECTION and not step.alarm
    ]
    # Each incident starts with one event that is not a repeat.
    assert sum(step.alarm for step in planned) == len(starts) - len(repeats)
    assert {step.incident_type for step in repeats} == {IncidentType.FALL}


def test_a_fall_is_repeated_and_a_fight_confirmed() -> None:
    planned = steps()
    by_key = defaultdict(list)
    for step in planned:
        by_key[(step.camera.code, step.incident_type, step.track_id)].append(step)
    for (_, kind, _), group in by_key.items():
        stages = [(step.event_type, step.alarm) for step in group]
        if kind is IncidentType.FALL:
            assert stages == [(EventType.DETECTION, True), (EventType.DETECTION, False)]
            assert group[1].at - group[0].at == REPEAT_AFTER
        elif kind is IncidentType.FIGHT:
            assert stages == [
                (EventType.SUSPICION, False),
                (EventType.CONFIRMATION, True),
            ]
            assert group[1].at - group[0].at == CONFIRM_AFTER
            assert group[0].episode_id == group[1].episode_id
        else:
            assert stages == [(EventType.DETECTION, True)]


def test_every_fight_has_its_own_episode() -> None:
    # A shared episode would attach the next confirmation to the last fight
    # as a repeat: its alarm would never ring.
    confirmations = [
        step for step in steps() if step.event_type is EventType.CONFIRMATION
    ]
    assert len(confirmations) > len(CAMERAS)  # more than one fight a camera
    episodes = [step.episode_id for step in confirmations]
    assert len(set(episodes)) == len(episodes)
    assert all(episode and RUN in episode for episode in episodes)


def test_no_incident_falls_in_the_repeat_window_of_the_last() -> None:
    last: dict[tuple[str, IncidentType], float] = {}
    for step in steps(seconds=1800, every=shortest_every(CAMERAS)):
        if not step.alarm:
            continue
        key = (step.camera.code, step.incident_type)
        if key in last:
            assert step.at - last[key] > REPEAT_WINDOW.total_seconds()
        last[key] = step.at
    # A camera's tracks are not reused by another of its incidents.
    tracks = Counter(
        (step.camera.code, step.track_id) for step in steps() if step.alarm
    )
    assert set(tracks.values()) == {1}


def test_incidents_start_only_inside_the_run() -> None:
    starts = defaultdict(list)
    for step in steps(seconds=100):
        if step.event_type is EventType.SUSPICION or (
            step.event_type is EventType.DETECTION and step.alarm
        ):
            starts[step.camera.code].append(step.at)
    assert sorted(starts) == [camera.code for camera in CAMERAS]
    for times in starts.values():
        assert max(times) < 100
        assert max(times) + 25 >= 100  # the next one would start after it


def test_the_shortest_interval_depends_on_the_fewest_types() -> None:
    # 65 s of window and room over 3 types; 4 when every camera has a zone.
    assert shortest_every(CAMERAS) == 22
    assert shortest_every([DrillCamera("a", zone_id=ZONE, zone_version=1)]) == 17


def test_a_stand_with_a_longer_repeat_window_needs_a_longer_interval() -> None:
    # REPEAT_WINDOW_SECONDS=120 on the stand: 125 s over 3 types.
    longer = timedelta(seconds=120)
    assert shortest_every(CAMERAS, longer) == 42
    with pytest.raises(ValueError, match="at least 42 s"):
        plan(CAMERAS, run_id=RUN, seconds=60, every=25, repeat_window=longer)
    steps = plan(CAMERAS, run_id=RUN, seconds=600, every=42, repeat_window=longer)
    last: dict[tuple[str, IncidentType], float] = {}
    for step in steps:
        if step.alarm:
            key = (step.camera.code, step.incident_type)
            if key in last:
                assert step.at - last[key] > longer.total_seconds()
            last[key] = step.at


@pytest.mark.parametrize(
    ("cameras", "every", "message"),
    [
        ([], 25, "no cameras"),
        ([DrillCamera("a"), DrillCamera("a")], 25, "named twice"),
        (CAMERAS, 21, "too often"),
    ],
)
def test_a_plan_that_cannot_work_is_refused(
    cameras: list[DrillCamera], every: float, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        plan(cameras, run_id=RUN, seconds=60, every=every)
