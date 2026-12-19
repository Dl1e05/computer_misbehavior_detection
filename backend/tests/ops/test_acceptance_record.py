"""The acceptance protocol of one test, as far as BE knows it (SRS §17.3)."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings
from app.db.models import Camera, ClockSkewRecord, DeadLetter, Incident, Notification
from app.db.schema import SCHEMA_REVISION
from app.domain.incident import Role
from app.mqtt.events import EventLimits, MlEvent, parse_event
from app.ops import acceptance_record as command
from app.ops.acceptance_record import FILL_IN, Record, cell, collect, render
from app.services.incidents import (
    IncidentTimings,
    create_from_detection,
    handle_confirmation,
    handle_suspicion,
)

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
UNTIL = T0 + timedelta(minutes=10)
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)


def ml_event(at: datetime, **changes: Any) -> MlEvent:
    raw: dict[str, Any] = {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": "cam-01",
        "occurred_at": at.isoformat(),
        "incident_type": "fall",
        "run_id": "run-1",
        "model_version": "fall-1.0",
        "participants": [{"track_id": 1, "confidence": 0.9}],
    } | changes
    event = parse_event(
        json.dumps(raw).encode(), EventLimits(received_at=at, max_future=timedelta(0))
    )
    assert isinstance(event, MlEvent), event
    return event


@pytest.fixture
async def camera(db_session: AsyncSession, camera_id: uuid.UUID) -> Camera:
    return await db_session.get_one(Camera, camera_id)


async def fall(session: AsyncSession, camera: Camera, at: datetime) -> Incident:
    return await create_from_detection(
        session, ml_event(at), camera=camera, zone=None, received_at=at, timings=TIMINGS
    )


async def test_the_window_is_collected(
    db_session: AsyncSession, camera: Camera
) -> None:
    first = await fall(db_session, camera, T0)  # the window's first moment
    # The first screen to get the alarm is its send time.
    for role, after in ((Role.HEAD_OF_SECURITY, 0.4), (Role.OPERATOR, 0.25)):
        await db_session.execute(
            update(Notification)
            .where(
                Notification.incident_id == first.id,
                Notification.target_role == role,
            )
            .values(delivered_at=T0 + timedelta(seconds=after))
        )
    await db_session.execute(
        update(Incident)
        .where(Incident.id == first.id)
        .values(status="IN_PROGRESS", in_progress_at=T0 + timedelta(seconds=20))
    )
    fight = {"incident_type": "fight", "episode_id": "e-1", "model_version": "fight-2"}
    for handler, stage, offset in (
        (handle_suspicion, "suspicion", 30),
        (handle_confirmation, "confirmation", 33),
    ):
        at = T0 + timedelta(seconds=offset)
        brawl_incident = await handler(
            db_session,
            ml_event(at, event_type=stage, **fight),
            camera=camera,
            zone=None,
            received_at=at,
            timings=TIMINGS,
        )
    # The fight's other messages reached a screen, its alarm did not.
    await db_session.execute(
        update(Notification)
        .where(
            Notification.incident_id == brawl_incident.id,
            Notification.payload_ref != "incident.created",
        )
        .values(delivered_at=T0 + timedelta(seconds=30.1))
    )
    # Outside the window: just before it, and at its end.
    await fall(db_session, camera, T0 - timedelta(seconds=1))
    await fall(db_session, camera, UNTIL)
    db_session.add_all(
        [
            DeadLetter(
                received_at=T0 + timedelta(seconds=5),
                topic="videoanalytics/v1/cameras/cam-09/events",
                failure_code="UNKNOWN_CAMERA",
                payload_hash="a" * 64,
            ),
            DeadLetter(
                received_at=UNTIL,
                topic="videoanalytics/v1/cameras/cam-09/events",
                failure_code="MALFORMED_JSON",
                payload_hash="b" * 64,
            ),
            ClockSkewRecord(
                camera_id=camera.id,
                event_id=uuid.uuid4(),
                occurred_at=T0 - timedelta(seconds=2.5),
                received_at=T0 + timedelta(seconds=1),
            ),
            # ML's clock ahead: negative, and the largest all the same.
            ClockSkewRecord(
                camera_id=camera.id,
                event_id=uuid.uuid4(),
                occurred_at=T0 + timedelta(seconds=7.5),
                received_at=T0 + timedelta(seconds=2),
            ),
        ]
    )
    await db_session.flush()

    record = await collect(db_session, T0, UNTIL)

    assert record.migration == SCHEMA_REVISION
    assert record.postgres and record.pgvector
    assert record.incident_count == 2
    assert record.statuses == {"IN_PROGRESS": 1, "NEW": 1}
    assert record.cameras == [camera.code]
    assert record.event_models == ["fall-1.0", "fight-2"]
    taken, brawl = record.incidents
    assert (taken.id, taken.incident_type, taken.status) == (
        first.id,
        "fall",
        "IN_PROGRESS",
    )
    assert taken.received_at == taken.alarm_received_at == T0
    assert taken.realtime_sent_at == T0 + timedelta(seconds=0.25)
    assert taken.changes == {"IN_PROGRESS": T0 + timedelta(seconds=20)}
    assert taken.clip_id is not None and taken.clip_state == "pending"
    # A fight: received at its suspicion, an alarm at its confirmation.
    assert brawl.received_at == T0 + timedelta(seconds=30)
    assert brawl.alarm_received_at == T0 + timedelta(seconds=33)
    assert brawl.realtime_sent_at is None  # its alarm reached no screen
    assert record.dead_letters == {"UNKNOWN_CAMERA": 1}
    assert (record.skew_count, record.skew_largest) == (2, 5.5)
    assert record.skew_camera == camera.code
    # Written now, by the database clock, not on 1 December.
    assert (record.audit, record.messages) == ({}, {})
    assert (record.face_vectors, record.identifications) == (0, {})


async def test_audit_and_messages_count_by_when_they_were_written(
    db_session: AsyncSession, camera: Camera
) -> None:
    # Their times are the database's own (now()), so the window is now.
    first = await fall(db_session, camera, T0)
    await db_session.execute(
        update(Notification)
        .where(
            Notification.incident_id == first.id,
            Notification.target_role == Role.OPERATOR,
        )
        .values(delivered_at=T0)
    )
    await fall(db_session, camera, T0 + timedelta(minutes=2))
    await db_session.flush()
    now = datetime.now(UTC)

    record = await collect(
        db_session, now - timedelta(hours=1), now + timedelta(hours=1)
    )

    assert record.incident_count == 0  # received on 1 December
    assert record.audit == {"incident.created SUCCESS": 2}
    assert len(record.audit_ids) == 2
    assert record.messages == {"incident.created": 4}  # two alarms, two roles
    assert record.messages_delivered == 1


async def test_only_the_first_incidents_are_listed(
    db_session: AsyncSession, camera: Camera, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(command, "SHOWN", 2)
    for minute in range(3):
        await fall(db_session, camera, T0 + timedelta(minutes=minute * 2))

    record = await collect(db_session, T0, UNTIL)

    assert (record.incident_count, len(record.incidents)) == (3, 2)
    assert "The first 2 of 3." in render(
        record, test_id="T-INC-01", tester=None, build="b"
    )


def fields(lines: list[str]) -> dict[str, str]:
    table = lines[lines.index("|---|---|") + 1 : lines.index("## Incidents") - 1]
    found = {}
    for line in table:
        name, value = line.strip("| ").split(" | ", 1)
        found[name] = value
    return found


def test_every_protocol_field_is_there_in_order() -> None:
    lines = render(
        Record(since=T0, until=UNTIL), test_id="T-SEC-03", tester=None, build="b"
    )
    assert list(fields(lines)) == [
        "Test ID",
        "Date and time",
        "Tester",
        "BE build",
        "Software versions",
        "Model versions",
        "Weights",
        "Hardware",
        "Input video",
        "Camera source IDs",
        "Expected BE result",
        "Actual BE result",
        "Timestamps",
        "Clock source and skew",
        "Audit link",
        "Clip reference",
        "Result",
        "Personal data note",
    ]


def test_what_be_cannot_know_is_left_to_fill_in() -> None:
    record = Record(since=T0, until=UNTIL, migration="old-1")
    found = fields(render(record, test_id="T-SEC-03", tester=None, build="abc123"))

    assert found["Test ID"] == "T-SEC-03"
    assert found["Date and time"] == (
        "2026-12-01T10:00:00.000Z to 2026-12-01T10:10:00.000Z (UTC)"
    )
    for name in ("Tester", "Input video"):
        assert found[name] == FILL_IN
    for name in ("Weights", "Hardware", "Result", "Expected BE result"):
        assert found[name].startswith(FILL_IN)
    assert found["BE build"] == (
        f"build abc123; migration old-1 (this code expects {SCHEMA_REVISION})"
    )
    assert "Python 3." in found["Software versions"]
    assert "FastAPI " in found["Software versions"]
    assert found["Camera source IDs"] == "none"
    assert found["Actual BE result"] == (
        "incidents 0; dead letters none; realtime messages, one per role sent to: 0, "
        "0 delivered to a screen of that role"
    )


def test_ml_text_cannot_break_the_table() -> None:
    record = Record(
        since=T0,
        until=UNTIL,
        migration=SCHEMA_REVISION,
        event_models=["fall|1\n# heading `code` \\"],
    )
    lines = render(record, test_id="T-INC-01", tester="A | B", build="b")
    found = fields(lines)

    assert found["Tester"] == "A \\| B"
    assert "fall\\|1 # heading 'code' \\\\" in found["Model versions"]
    assert not any(line.startswith("# heading") for line in lines)
    assert found["BE build"] == f"build b; migration {SCHEMA_REVISION}"
    assert cell("a\tb\r\nc") == "a b c"


def test_the_audit_query_covers_the_window() -> None:
    record = Record(since=T0, until=UNTIL, audit_ids=[uuid.UUID(int=1)])
    lines = render(record, test_id="T-AU-01", tester=None, build="b")
    query = lines[lines.index("```sql") + 1 : lines.index("```")]
    assert (
        "WHERE occurred_at >= '2026-12-01T10:00:00.000Z' "
        "AND occurred_at < '2026-12-01T10:10:00.000Z'"
    ) in query
    assert lines[-1] == "First IDs: 00000000-0000-0000-0000-000000000001"


# The command


ARGS = ["--test-id", "T-INC-01", "--since", "2026-12-01T10:00:00Z",
        "--until", "2026-12-01T10:10:00Z"]  # fmt: skip


def test_the_command_prints_the_record(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: list[Any] = []

    async def fake(settings: Settings, since: datetime, until: datetime) -> Record:
        asked.extend([since, until])
        return Record(since=since, until=until, migration=SCHEMA_REVISION)

    monkeypatch.setattr(command, "run", fake)
    monkeypatch.setattr(command, "get_settings", lambda: None)
    monkeypatch.setenv("BE_BUILD", "abc1234-dirty")

    assert command.main([*ARGS, "--tester", "T. Tester"]) == 0
    assert asked == [T0, UNTIL]
    out = capsys.readouterr().out
    assert out.startswith("# Acceptance record T-INC-01\n")
    assert "| BE build | build abc1234-dirty; migration " in out
    assert "| Tester | T. Tester |" in out

    monkeypatch.delenv("BE_BUILD")
    command.main(ARGS)
    assert "| BE build | build unknown;" in capsys.readouterr().out


@pytest.mark.parametrize(
    "args",
    [
        ["--test-id", "INC-01", *ARGS[2:]],
        ["--test-id", "T-INC-01\n", *ARGS[2:]],
        [*ARGS[:4], "--until", "2026-12-01T10:00:00Z"],
        [*ARGS[:2], "--since", "2026-12-01T10:00:00", *ARGS[4:]],
    ],
    ids=["not-an-id", "line-break", "empty-window", "no-zone"],
)
def test_the_command_refuses_wrong_arguments(
    args: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(*args: Any) -> Record:
        raise AssertionError("ran anyway")

    monkeypatch.setattr(command, "run", never)
    with pytest.raises(SystemExit) as stopped:
        command.main(args)
    assert stopped.value.code == 2


def test_without_a_database_it_exits_2(
    migrated_db: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = migrated_db.model_copy(
        update={"db_password": SecretStr("not-the-password")}
    )
    monkeypatch.setattr(command, "get_settings", lambda: broken)

    assert command.main(ARGS) == 2
    out, err = capsys.readouterr()
    # Not into the protocol's file, where it could pass for the protocol.
    assert out == ""
    assert err.startswith("acceptance record: the database cannot be used (")
    assert "not-the-password" not in err


async def test_it_reads_the_database_as_the_app(migrated_db: Settings) -> None:
    # The app's own login may read everything the record needs.
    record = await command.run(migrated_db, T0, T0 + timedelta(seconds=1))
    assert record.migration == SCHEMA_REVISION
    assert record.incident_count == 0


async def test_the_printed_audit_query_runs(
    db_session: AsyncSession, camera: Camera
) -> None:
    await fall(db_session, camera, T0)
    await db_session.flush()
    now = datetime.now(UTC)
    record = await collect(
        db_session, now - timedelta(hours=1), now + timedelta(hours=1)
    )
    lines = render(record, test_id="T-AU-01", tester=None, build="b")
    query = "\n".join(lines[lines.index("```sql") + 1 : lines.index("```")])

    found = (await db_session.execute(text(query))).all()

    assert [row.id for row in found] == record.audit_ids
