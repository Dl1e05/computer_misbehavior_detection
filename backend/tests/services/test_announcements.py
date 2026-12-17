"""Every change announces the right messages to the right roles (BE-FR-31)."""

import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import Camera, Incident, Notification, Timer
from app.domain.incident import (
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
)
from app.domain.state_machine import Action
from app.mqtt.events import EventLimits, MlEvent, parse_event
from app.services import incident_actions
from app.services.incident_actions import ActionFailed, ActionRequest
from app.services.incidents import (
    IncidentTimings,
    create_from_detection,
    handle_confirmation,
    handle_suspicion,
)
from app.services.timers import fire_due_timers

RECEIVED_AT = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)
BOTH = [Role.HEAD_OF_SECURITY, Role.OPERATOR]


def event(**changes: Any) -> MlEvent:
    payload = {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": "cam-01",
        "occurred_at": "2026-12-04T08:59:59Z",
        "incident_type": "fall",
        "run_id": "run-1",
        "model_version": "fall-1.0",
        "participants": [{"track_id": 1, "confidence": 0.9}],
    } | changes
    limits = EventLimits(received_at=RECEIVED_AT, max_future=timedelta(seconds=60))
    parsed = parse_event(json.dumps(payload).encode(), limits)
    assert isinstance(parsed, MlEvent), parsed
    return parsed


def fight(event_type: str) -> MlEvent:
    return event(event_type=event_type, incident_type="fight", episode_id="ep-1")


@pytest.fixture
async def camera(db_session: AsyncSession, camera_id: uuid.UUID) -> Camera:
    return await db_session.get_one(Camera, camera_id)


async def sent(session: AsyncSession) -> list[tuple[str, list[Role]]]:
    """(message type, roles) of every message announced, sorted.

    Sorted, not in order: the log rows of one transaction share created_at
    and have random ids, so their order cannot be read back.
    """
    rows = await session.scalars(select(Notification))
    messages: dict[tuple[str, uuid.UUID | None], list[Role]] = {}
    for row in rows:
        messages.setdefault((row.payload_ref, row.incident_id), []).append(
            row.target_role
        )
    return sorted((kind, sorted(roles)) for (kind, _), roles in messages.items())


async def handle(session: AsyncSession, camera: Camera, ml_event: MlEvent) -> Incident:
    handler = {
        "detection": create_from_detection,
        "suspicion": handle_suspicion,
        "confirmation": handle_confirmation,
    }[ml_event.event_type.value]
    return await handler(
        session,
        ml_event,
        camera=camera,
        zone=None,
        received_at=RECEIVED_AT,
        timings=TIMINGS,
    )


# From ML events


async def test_detection_is_an_alarm(db_session: AsyncSession, camera: Camera) -> None:
    await handle(db_session, camera, event())
    assert await sent(db_session) == [("incident.created", BOTH)]


async def test_suspicion_then_confirmation(
    db_session: AsyncSession, camera: Camera
) -> None:
    await handle(db_session, camera, fight("suspicion"))
    await handle(db_session, camera, fight("suspicion"))  # a repeat: an update
    await handle(db_session, camera, fight("confirmation"))

    assert await sent(db_session) == [
        ("incident.created", BOTH),
        ("incident.updated", BOTH),
        ("suspicion.created", BOTH),
        ("suspicion.resolved", BOTH),
    ]


async def test_confirmation_without_suspicion_is_only_an_alarm(
    db_session: AsyncSession, camera: Camera
) -> None:
    # T1 and T3 together: the screen never saw the suspicion.
    await handle(db_session, camera, fight("confirmation"))
    await handle(db_session, camera, fight("confirmation"))  # a repeat

    # The repeat is attached: an update, never a second alarm.
    assert await sent(db_session) == [
        ("incident.created", BOTH),
        ("incident.updated", BOTH),
    ]


# From timers


@pytest.fixture
async def sessions(db_session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


async def test_unconfirmed_suspicion_is_resolved(
    db_session: AsyncSession,
    camera: Camera,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    await handle(db_session, camera, fight("suspicion"))

    await fire_due_timers(sessions, RECEIVED_AT + timedelta(seconds=10))

    assert await sent(db_session) == [
        ("suspicion.created", BOTH),
        ("suspicion.resolved", BOTH),
    ]


async def test_escalation_goes_to_the_head_of_security_only(
    db_session: AsyncSession,
    camera: Camera,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    await handle(db_session, camera, event())

    await fire_due_timers(sessions, RECEIVED_AT + timedelta(seconds=30))

    assert await sent(db_session) == [
        ("escalation.raised", [Role.HEAD_OF_SECURITY]),
        ("incident.created", BOTH),
    ]


async def test_cancelled_timer_announces_nothing(
    db_session: AsyncSession,
    camera: Camera,
    sessions: async_sessionmaker[AsyncSession],
) -> None:
    incident = await handle(db_session, camera, event())
    incident.status = IncidentStatus.IN_PROGRESS  # taken meanwhile
    await db_session.flush()
    before = await sent(db_session)

    await fire_due_timers(sessions, RECEIVED_AT + timedelta(seconds=30))

    assert await sent(db_session) == before
    (timer,) = await db_session.scalars(select(Timer))
    assert timer.kind is TimerKind.ESCALATION


# From operator actions


async def take(
    session: AsyncSession, incident_id: uuid.UUID, expected: IncidentStatus
) -> None:
    await incident_actions.perform(
        session,
        incident_id,
        ActionRequest(Action.TAKE_INTO_WORK, expected),
        actor_id=uuid.uuid4(),
        actor_role=Role.OPERATOR,
        now=RECEIVED_AT,
        request_id=None,
    )


async def test_action_is_an_update(db_session: AsyncSession, camera: Camera) -> None:
    incident = await handle(db_session, camera, event())

    await take(db_session, incident.id, IncidentStatus.NEW)

    assert await sent(db_session) == [
        ("incident.created", BOTH),
        ("incident.updated", BOTH),
    ]


async def test_refused_action_announces_nothing(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.IN_PROGRESS,
        camera_id=camera_id,
        occurred_at=RECEIVED_AT,
        created_received_at=RECEIVED_AT,
        model_version="test-model-1",
    )
    db_session.add(incident)
    await db_session.flush()

    with pytest.raises(ActionFailed):
        await take(db_session, incident.id, IncidentStatus.NEW)

    assert await sent(db_session) == []
