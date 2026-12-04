import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Clip, Incident, Participant, Timer
from app.domain.incident import (
    IncidentStatus,
    IncidentType,
    Severity,
    TimerKind,
    TimerState,
)
from app.services.incident_queries import card

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def make_incident(camera_id: uuid.UUID, **changes: object) -> Incident:
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=T0,
        created_received_at=T0,
        model_version="test-model-1",
    )
    for name, value in changes.items():
        setattr(incident, name, value)
    return incident


def participant(incident_id: uuid.UUID, run_id: str, track_id: int) -> Participant:
    return Participant(
        incident_id=incident_id,
        run_id=run_id,
        track_id=track_id,
        confidence=0.9,
        model_version="test-model-1",
    )


@pytest.fixture
async def incident(db_session: AsyncSession, camera_id: uuid.UUID) -> Incident:
    incident = make_incident(camera_id)
    db_session.add(incident)
    await db_session.flush()
    return incident


async def test_card_has_every_part(
    db_session: AsyncSession, incident: Incident, camera_id: uuid.UUID
) -> None:
    db_session.add_all(
        [
            participant(incident.id, "run-1", 3),
            Timer(
                incident_id=incident.id,
                kind=TimerKind.ESCALATION,
                deadline_at=T0 + timedelta(seconds=30),
            ),
            Clip(
                incident_id=incident.id, start_at=T0, end_at=T0 + timedelta(seconds=10)
            ),
        ]
    )
    await db_session.flush()

    found = await card(db_session, incident.id)

    assert found is not None
    assert found.incident.id == incident.id
    assert found.camera.id == camera_id
    assert found.zone is None
    assert [p.track_id for p in found.participants] == [3]
    assert [t.kind for t in found.pending_timers] == [TimerKind.ESCALATION]
    assert found.clip is not None
    assert found.clip.start_at == T0


async def test_unknown_incident_has_no_card(db_session: AsyncSession) -> None:
    assert await card(db_session, uuid.uuid4()) is None


async def test_zone_is_on_the_card(
    db_session: AsyncSession, camera_id: uuid.UUID, zone_id: uuid.UUID
) -> None:
    incident = make_incident(
        camera_id,
        incident_type=IncidentType.ZONE_INTRUSION,
        severity=Severity.MEDIUM,
        zone_id=zone_id,
    )
    db_session.add(incident)
    await db_session.flush()

    found = await card(db_session, incident.id)

    assert found is not None
    assert found.zone is not None
    assert found.zone.id == zone_id


async def test_only_running_timers_are_shown(
    db_session: AsyncSession, incident: Incident
) -> None:
    # A fight: its suspicion timer was cancelled by the confirmation (T3),
    # its escalation is still running.
    db_session.add_all(
        [
            Timer(
                incident_id=incident.id,
                kind=TimerKind.SUSPICION_TIMEOUT,
                deadline_at=T0 + timedelta(seconds=10),
                state=TimerState.CANCELLED,
            ),
            Timer(
                incident_id=incident.id,
                kind=TimerKind.ESCALATION,
                deadline_at=T0 + timedelta(seconds=40),
            ),
        ]
    )
    await db_session.flush()

    found = await card(db_session, incident.id)

    assert found is not None
    assert [t.kind for t in found.pending_timers] == [TimerKind.ESCALATION]


async def test_participants_in_a_fixed_order(
    db_session: AsyncSession, incident: Incident
) -> None:
    db_session.add_all(
        [
            participant(incident.id, "run-2", 0),
            participant(incident.id, "run-1", 7),
            participant(incident.id, "run-1", 2),
        ]
    )
    await db_session.flush()

    found = await card(db_session, incident.id)

    assert found is not None
    assert [(p.run_id, p.track_id) for p in found.participants] == [
        ("run-1", 2),
        ("run-1", 7),
        ("run-2", 0),
    ]


async def test_card_without_clip_or_participants(
    db_session: AsyncSession, incident: Incident
) -> None:
    # A suspicion has no clip yet; a fire has no participants.
    found = await card(db_session, incident.id)

    assert found is not None
    assert found.clip is None
    assert found.participants == []
    assert found.pending_timers == []


async def test_other_incidents_parts_are_not_mixed_in(
    db_session: AsyncSession, incident: Incident, camera_id: uuid.UUID
) -> None:
    other = make_incident(camera_id)
    db_session.add(other)
    await db_session.flush()
    db_session.add_all(
        [
            participant(other.id, "run-1", 1),
            Timer(incident_id=other.id, kind=TimerKind.ESCALATION, deadline_at=T0),
            Clip(incident_id=other.id, start_at=T0, end_at=T0 + timedelta(seconds=5)),
        ]
    )
    await db_session.flush()

    found = await card(db_session, incident.id)

    assert found is not None
    assert found.participants == []
    assert found.pending_timers == []
    assert found.clip is None
