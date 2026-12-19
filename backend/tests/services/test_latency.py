"""Alarm latency and API timings for the acceptance runs (BE-NFR-03/04)."""

import io
import json
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config import Settings
from app.db.models import Camera, Notification
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import IncidentType, Role
from app.domain.notification import NotificationKind
from app.mqtt.events import EventLimits, MlEvent, parse_event
from app.ops import latency as command
from app.services import realtime
from app.services.incidents import (
    IncidentTimings,
    create_from_detection,
    handle_confirmation,
    handle_suspicion,
)
from app.services.latency import (
    AlarmLatencies,
    alarm_latencies,
    api_timings,
    percentile,
)

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)  # in the past: until is now
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)
ALARM = "incident.created"


# Percentiles


def test_percentile_is_nearest_rank() -> None:
    values = [float(n) for n in range(30, 0, -1)]  # any order
    assert percentile(values, 50) == 15
    # With 30 values, p95 is the 29th: one slow alarm in 30 is allowed.
    assert percentile(values, 95) == 29
    assert percentile(values, 100) == 30
    assert percentile([0.4], 95) == 0.4


@pytest.mark.parametrize("share", [0, -5, 100.1])
def test_percentile_share_must_be_in_range(share: float) -> None:
    with pytest.raises(ValueError, match="share"):
        percentile([1.0], share)


def test_percentile_of_nothing_is_an_error() -> None:
    with pytest.raises(ValueError, match="no values"):
        percentile([], 50)


# The alarms of a run


def ml_event(received_at: datetime, **changes: Any) -> MlEvent:
    payload = {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": "cam-01",
        "occurred_at": received_at.isoformat(),
        "incident_type": "fall",
        "run_id": "run-1",
        "model_version": "m-1.0",
        "participants": [{"track_id": 1, "confidence": 0.9}],
    } | changes
    limits = EventLimits(received_at=received_at, max_future=timedelta(seconds=60))
    parsed = parse_event(json.dumps(payload).encode(), limits)
    assert isinstance(parsed, MlEvent), parsed
    return parsed


async def detection(
    session: AsyncSession, camera: Camera, received_at: datetime, kind: str = "fall"
) -> uuid.UUID:
    incident = await create_from_detection(
        session,
        ml_event(received_at, incident_type=kind),
        camera=camera,
        zone=None,
        received_at=received_at,
        timings=TIMINGS,
    )
    return incident.id


async def fight(
    session: AsyncSession,
    camera: Camera,
    suspected_at: datetime,
    confirmed_at: datetime,
) -> uuid.UUID:
    episode = {"incident_type": "fight", "episode_id": uuid.uuid4().hex}
    for handler, at, stage in (
        (handle_suspicion, suspected_at, "suspicion"),
        (handle_confirmation, confirmed_at, "confirmation"),
    ):
        incident = await handler(
            session,
            ml_event(at, event_type=stage, **episode),
            camera=camera,
            zone=None,
            received_at=at,
            timings=TIMINGS,
        )
    return incident.id


async def sent(
    session: AsyncSession,
    incident_id: uuid.UUID,
    at: datetime,
    *,
    role: Role = Role.OPERATOR,
    message: str = ALARM,
) -> None:
    await session.execute(
        update(Notification)
        .where(
            Notification.incident_id == incident_id,
            Notification.target_role == role,
            Notification.payload_ref == message,
        )
        .values(delivered_at=at)
    )


async def every_message_sent(session: AsyncSession, at: datetime) -> None:
    """Every message of every incident sent at this (late) moment."""
    await session.execute(update(Notification).values(delivered_at=at))


@pytest.fixture
async def camera(db_session: AsyncSession, camera_id: uuid.UUID) -> Camera:
    return await db_session.get_one(Camera, camera_id)


async def measured(session: AsyncSession, **window: Any) -> AlarmLatencies:
    return await alarm_latencies(
        session,
        since=window.get("since", T0),
        until=window.get("until", T0 + timedelta(hours=1)),
        **({"role": window["role"]} if "role" in window else {}),
    )


async def test_latency_counts_from_receipt_to_send(
    db_session: AsyncSession, camera: Camera
) -> None:
    fall = await detection(db_session, camera, T0 + timedelta(seconds=1))
    fire = await detection(db_session, camera, T0 + timedelta(seconds=2), "fire")
    brawl = await fight(
        db_session,
        camera,
        suspected_at=T0 + timedelta(seconds=3),
        confirmed_at=T0 + timedelta(seconds=7),
    )
    # Other messages (the suspicion, a role not asked about) sent much later:
    # only the operator's alarm counts.
    await every_message_sent(db_session, T0 + timedelta(minutes=5))
    await sent(db_session, fall, T0 + timedelta(seconds=1.25))
    await sent(db_session, fire, T0 + timedelta(seconds=3))
    # A fight counts from its confirmation, not its suspicion (BE-NFR-03).
    await sent(db_session, brawl, T0 + timedelta(seconds=7.5))

    result = await measured(db_session)

    assert sorted(result.seconds) == [0.25, 0.5, 1.0]
    assert result.by_type == Counter(
        {IncidentType.FALL: 1, IncidentType.FIRE: 1, IncidentType.FIGHT: 1}
    )
    assert (result.received, result.not_sent) == (3, 0)


async def test_an_alarm_no_screen_got_is_not_sent(
    db_session: AsyncSession, camera: Camera
) -> None:
    fall = await detection(db_session, camera, T0)
    await sent(db_session, fall, T0 + timedelta(seconds=2), role=Role.HEAD_OF_SECURITY)

    operator = await measured(db_session)
    head = await measured(db_session, role=Role.HEAD_OF_SECURITY)

    assert (operator.seconds, operator.not_sent, operator.received) == ([], 1, 1)
    assert (head.seconds, head.not_sent) == ([2.0], 0)


async def test_only_alarms_received_in_the_window_count(
    db_session: AsyncSession, camera: Camera
) -> None:
    since, until = T0, T0 + timedelta(minutes=30)
    # Fall and fire by turns: two falls a second apart would be one (a repeat).
    for at, kind in (
        (since - timedelta(seconds=1), "fall"),
        (since, "fire"),
        (until - timedelta(seconds=1), "fall"),
        (until, "fire"),
    ):
        await detection(db_session, camera, at, kind)
    await every_message_sent(db_session, until + timedelta(seconds=1))
    # A suspicion nobody confirmed never rang: not an alarm at all.
    await handle_suspicion(
        db_session,
        ml_event(since, event_type="suspicion", incident_type="fight", episode_id="e"),
        camera=camera,
        zone=None,
        received_at=since,
        timings=TIMINGS,
    )

    result = await measured(db_session, since=since, until=until)

    assert result.received == 2  # since itself, and just before until
    assert sorted(result.seconds) == [2.0, 1801.0]


def test_the_alarm_kind_is_only_the_incident_created_message() -> None:
    # The report finds alarms by their kind; another message of that kind
    # would be measured as an alarm.
    alarms = [
        kind for kind, of in realtime._KIND.items() if of is NotificationKind.ALARM
    ]
    assert alarms == [realtime.MessageType.INCIDENT_CREATED]


def run(seconds: list[float], not_sent: int = 0) -> AlarmLatencies:
    return AlarmLatencies(
        seconds=seconds,
        by_type=Counter({IncidentType.FALL: len(seconds) + not_sent}),
        not_sent=not_sent,
    )


def test_thirty_quick_alarms_meet_the_target() -> None:
    assert run([0.1] * 30).problems() == []
    # p95 of 30 is the 29th: one slow alarm is within it, p95 exactly 3 s too.
    assert run([0.1] * 29 + [60.0]).problems() == []
    assert run([3.0] * 30).problems() == []


def test_what_misses_the_alarm_target() -> None:
    assert run([0.1] * 28 + [3.001] * 2).problems() == ["p95 above the target"]
    assert run([0.1] * 29).problems() == ["only 29 alarms, at least 30 needed"]
    assert run([0.1] * 30, not_sent=1).problems() == [
        "1 alarms were not sent to a screen"
    ]


def test_the_alarm_report() -> None:
    result = AlarmLatencies(
        seconds=[0.5] * 29 + [2.0],
        by_type=Counter({IncidentType.FIRE: 10, IncidentType.FALL: 21}),
        not_sent=1,
    )
    assert command.alarm_report(result, role=Role.OPERATOR) == [
        "alarms received: 31 (fall 21, fire 10)",
        "sent to OPERATOR screens: 30; not sent (no OPERATOR screen connected): 1",
        "receipt to realtime send: p50 0.500 s, p95 0.500 s, max 2.000 s "
        "(target: p95 at most 3 s over at least 30 alarms)",
        "target not met: 1 alarms were not sent to a screen",
    ]
    assert command.alarm_report(run([]), role=Role.OPERATOR)[2].startswith(
        "receipt to realtime send: nothing measured"
    )


# The feed and card timings, from the API log

CARD_ID = "3f2b8c1e-5d4a-4e6f-9a7b-1c2d3e4f5a6b"


def line(request: str, prefix: str = "") -> str:
    return (
        f"{prefix}2026-12-19 10:00:00,001 INFO app.api.request_id: {request} "
        "request=0f1e2d\n"
    )


def test_feed_and_card_are_timed_from_their_lines() -> None:
    timings = api_timings(
        [
            line("GET /api/v1/incidents 200 12ms"),
            line("GET /api/v1/incidents 200 30ms", prefix="api-1  | "),
            line(f"GET /api/v1/incidents/{CARD_ID} 200 7ms"),
            line(f"GET /api/v1/incidents/{CARD_ID.upper()} 200 9ms"),
            # Refused or failed: counted, not timed.
            line("GET /api/v1/incidents 401 1ms"),
            line(f"GET /api/v1/incidents/{CARD_ID} 404 2ms"),
            # Other requests and other lines.
            line(f"GET /api/v1/incidents/{CARD_ID}/history 200 900ms"),
            line(f"POST /api/v1/incidents/{CARD_ID}/take 200 900ms"),
            line("GET /api/v1/archive/clips 200 900ms"),
            "2026-12-19 10:00:00,001 INFO app.other: GET /api/v1/incidents "
            "200 900ms request=1\n",
            "INFO:     Started server process [1]\n",
        ]
    )
    assert timings.ms == {
        "GET /api/v1/incidents": [12.0, 30.0],
        "GET /api/v1/incidents/{id}": [7.0, 9.0],
    }
    assert timings.not_ok == Counter(
        {"GET /api/v1/incidents": 1, "GET /api/v1/incidents/{id}": 1}
    )
    assert timings.problems() == []


def test_what_misses_the_api_target() -> None:
    feed_only = api_timings([line("GET /api/v1/incidents 200 12ms")])
    assert feed_only.problems() == ["no card requests in the log"]

    slow = api_timings(
        [line("GET /api/v1/incidents 200 501ms")]
        + [line(f"GET /api/v1/incidents/{CARD_ID} 200 500ms")]
    )
    assert slow.problems() == ["feed p95 above the target"]


def test_the_api_report() -> None:
    timings = api_timings(
        [line("GET /api/v1/incidents 200 12ms"), line("GET /api/v1/incidents 401 1ms")]
    )
    assert command.api_report(timings) == [
        "feed (GET /api/v1/incidents): 1 answered, p50 12 ms, p95 12 ms, max 12 ms; "
        "1 refused or failed, not timed",
        "card (GET /api/v1/incidents/{id}): 0 answered, nothing measured",
        "(target: p95 at most 500 ms)",
        "target not met: no card requests in the log",
    ]


# The command


@pytest.mark.parametrize(
    ("lines", "code"),
    [
        ([line("GET /api/v1/incidents 200 12ms"),
          line(f"GET /api/v1/incidents/{CARD_ID} 200 3ms")], 0),
        ([line("GET /api/v1/incidents 200 12ms")], 1),
    ],
    ids=["met", "not-met"],
)  # fmt: skip
def test_api_command_reads_the_log_from_stdin(
    lines: list[str],
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("".join(lines)))
    assert command.main(["api"]) == code
    assert capsys.readouterr().out.startswith(
        "feed (GET /api/v1/incidents): 1 answered"
    )


@pytest.mark.parametrize(
    ("seconds", "code"), [([0.1] * 30, 0), ([0.1] * 3, 1)], ids=["met", "not-met"]
)
def test_alarms_command_measures_the_window(
    seconds: list[float],
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    asked: dict[str, Any] = {}

    async def fake(settings: Settings, **window: Any) -> AlarmLatencies:
        asked.update(window)
        return run(seconds)

    monkeypatch.setattr(command, "measure_alarms", fake)
    monkeypatch.setattr(command, "get_settings", lambda: None)

    assert command.main(["alarms", "--since", "2026-12-01T12:00:00+02:00"]) == code
    assert asked["since"] == T0
    assert asked["role"] is Role.OPERATOR
    assert abs(asked["until"] - datetime.now(UTC)) < timedelta(minutes=1)
    out = capsys.readouterr().out
    assert out.startswith(f"alarms received: {len(seconds)} (fall {len(seconds)})")

    command.main(
        ["alarms", "--since", "2026-12-01T10:00Z", "--until", "2026-12-01T10:30Z"]
        + ["--role", "HEAD_OF_SECURITY"]
    )
    assert asked == {
        "since": T0,
        "until": T0 + timedelta(minutes=30),
        "role": Role.HEAD_OF_SECURITY,
    }


@pytest.mark.parametrize(
    "args",
    [
        ["alarms"],
        ["alarms", "--since", "2026-12-01T10:00"],  # no time zone
        ["alarms", "--since", "2026-12-01T10:00Z", "--until", "2026-12-01T10:00Z"],
        ["alarms", "--since", "2026-12-01T10:00Z", "--role", "ADMINISTRATOR"],
    ],
    ids=["no-since", "no-zone", "empty-window", "administrator"],
)
def test_alarms_command_refuses_a_wrong_window(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(settings: Settings, **window: Any) -> AlarmLatencies:
        raise AssertionError("measured anyway")

    monkeypatch.setattr(command, "measure_alarms", never)
    with pytest.raises(SystemExit) as stopped:
        command.main(args)
    assert stopped.value.code == 2


@pytest.mark.parametrize(
    "change",
    [{"db_port": 1}, {"db_password": SecretStr("not-the-password")}],
    ids=["refused", "wrong-login"],
)
def test_a_database_it_cannot_use_exits_2(
    migrated_db: Settings,
    change: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = migrated_db.model_copy(update=change)
    monkeypatch.setattr(command, "get_settings", lambda: broken)

    assert command.main(["alarms", "--since", "2026-12-01T10:00Z"]) == 2
    out, err = capsys.readouterr()
    # Not into the report's file, where it could pass for the report.
    assert out == ""
    assert err.startswith("latency: the database cannot be used (")
    assert "not-the-password" not in err


@pytest.fixture
async def committed(migrated_db: Settings) -> AsyncIterator[AsyncSession]:
    """A session whose work is committed, for the command's own connection."""
    engine = build_engine(migrated_db)
    try:
        async with create_session_factory(engine)() as session:
            yield session
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE cameras, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


async def test_the_command_reads_what_was_committed(
    committed: AsyncSession, migrated_db: Settings
) -> None:
    camera = Camera(
        code="cam-01",
        name="Camera",
        source_type=CameraSourceType.RTSP,
        source_ref="rtsp://media-server/cam-01",
    )
    committed.add(camera)
    await committed.flush()
    fall = await detection(committed, camera, T0)
    await sent(committed, fall, T0 + timedelta(seconds=0.75))
    await committed.commit()

    result = await command.measure_alarms(
        migrated_db, since=T0, until=T0 + timedelta(hours=1), role=Role.OPERATOR
    )
    head = await command.measure_alarms(
        migrated_db, since=T0, until=T0 + timedelta(hours=1), role=Role.HEAD_OF_SECURITY
    )

    assert (result.seconds, result.not_sent) == ([0.75], 0)
    assert (head.seconds, head.not_sent) == ([], 1)
