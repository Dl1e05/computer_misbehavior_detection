"""Announcing changes: delivered after commit, never after a rollback (§9.4).

Real connections: a NOTIFY is delivered only when its transaction really
commits, which the test's rolled-back connection never does.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import asyncpg
import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import Camera, Identification, Incident, Notification, Participant
from app.db.session import build_engine, create_session_factory
from app.domain.analytics import (
    NO_HEARTBEAT_YET,
    AnalyticsLossReason,
    AnalyticsStatus,
    NoHeartbeatYet,
)
from app.domain.camera import CameraSourceType, CameraStatus
from app.domain.identification import IdentificationStatus
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind
from app.services.realtime import (
    CHANNEL,
    MessageType,
    announce,
    announce_analytics_status,
    announce_camera_status,
    announce_identification,
    audience,
)

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
# audience() sorts roles by name.
EVERY_ROLE = [Role.ADMINISTRATOR, Role.HEAD_OF_SECURITY, Role.OPERATOR]
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    # Status messages' rows belong to no incident, so the
                    # cascade from cameras does not reach them.
                    text("TRUNCATE cameras, audit_entries, notifications CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def heard(migrated_db: Settings) -> AsyncIterator[list[dict[str, Any]]]:
    """Every message on the channel, as the API process will listen."""
    url = migrated_db.database_url.set(drivername="postgresql")
    connection = await asyncpg.connect(url.render_as_string(hide_password=False))
    messages: list[dict[str, Any]] = []

    def on_message(*args: Any) -> None:
        messages.append(json.loads(args[3]))  # (connection, pid, channel, payload)

    await connection.add_listener(CHANNEL, on_message)
    try:
        yield messages
    finally:
        await connection.close()


async def new_incident(session: AsyncSession) -> Incident:
    camera = Camera(
        code=f"cam-{uuid.uuid4().hex[:6]}",
        name="Camera",
        source_type=CameraSourceType.RTSP,
        source_ref="rtsp://user:secret@media/cam",
    )
    session.add(camera)
    await session.flush()
    incident = Incident(
        incident_type=IncidentType.FIRE,
        severity=Severity.CRITICAL,
        status=IncidentStatus.NEW,
        camera_id=camera.id,
        occurred_at=NOW,
        created_received_at=NOW,
        model_version="test-model-1",
    )
    session.add(incident)
    await session.flush()
    return incident


def about(heard: list[dict[str, Any]], incident: Incident) -> list[dict[str, Any]]:
    """The messages about this incident only: the channel is shared, so
    another test committing at the same time must not disturb this one."""
    return [
        message for message in heard if message.get("incident_id") == str(incident.id)
    ]


async def settle() -> None:
    # Notifications travel on another connection; give them a moment.
    await asyncio.sleep(0.2)


async def test_message_is_delivered_after_commit(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.INCIDENT_CREATED, incident)
        await settle()
        assert about(heard, incident) == []  # not before the commit
        await session.commit()
    await settle()

    (message,) = about(heard, incident)
    assert message["type"] == "incident.created"
    assert message["incident_id"] == str(incident.id)
    assert message["status"] == "NEW"
    assert message["severity"] == "CRITICAL"
    assert message["incident_type"] == "fire"
    assert message["version"] == incident.version
    assert message["sound"] is True


async def test_rolled_back_change_is_never_announced(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.INCIDENT_CREATED, incident)
        await session.rollback()
    await settle()

    assert about(heard, incident) == []


async def test_message_carries_no_content(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    # It names the change; details are read over REST (§9.4).
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
    await settle()

    (message,) = about(heard, incident)
    assert set(message) == {
        "type",
        "message_id",
        "incident_id",
        "version",
        "status",
        "incident_type",
        "severity",
        "camera_id",
        "clip_state",
        "participant_count",
        "sound",
        "notifications",
    }
    assert "secret" not in json.dumps(message)
    assert message["sound"] is False
    assert message["participant_count"] == 0


async def test_message_counts_the_incidents_participants(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    # §9.3: how many took part, this incident's only.
    async with sessions() as session:
        incident = await new_incident(session)
        other = await new_incident(session)
        for owner, track in ((incident, 1), (incident, 2), (other, 1)):
            session.add(
                Participant(
                    incident_id=owner.id,
                    run_id="run-1",
                    track_id=track,
                    confidence=0.9,
                    model_version="fire-1.0",
                )
            )
        # Not flushed yet: the count must still see them.
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
    await settle()

    (message,) = about(heard, incident)
    assert message["participant_count"] == 2


async def test_delivery_log_has_one_row_per_role(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.ESCALATION_RAISED, incident)
        await session.commit()
    await settle()

    async with sessions() as session:
        (row,) = await session.scalars(select(Notification))
    assert row.target_role is Role.HEAD_OF_SECURITY
    assert row.kind is NotificationKind.ESCALATION
    assert row.payload_ref == "escalation.raised"
    assert row.delivered_at is None
    (message,) = about(heard, incident)
    assert message["notifications"] == {"HEAD_OF_SECURITY": str(row.id)}


async def test_messages_of_one_change_share_the_version_not_the_id(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    # T3 sends two messages without changing the incident in between. A
    # client must key "seen already" on message_id: on version alone it
    # would drop the alarm of a confirmed fight.
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.SUSPICION_RESOLVED, incident)
        await announce(session, MessageType.INCIDENT_CREATED, incident)
        await session.commit()
    await settle()

    resolved, created = about(heard, incident)
    assert resolved["version"] == created["version"]
    assert resolved["message_id"] != created["message_id"]
    assert created["sound"] is True


@pytest.mark.parametrize(
    ("message_type", "roles"),
    [
        (MessageType.SUSPICION_CREATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.SUSPICION_RESOLVED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.INCIDENT_CREATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.INCIDENT_UPDATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.ESCALATION_RAISED, [Role.HEAD_OF_SECURITY]),
        (MessageType.ESCALATION_ACKNOWLEDGED, [Role.HEAD_OF_SECURITY]),
        (
            MessageType.IDENTIFICATION_UPDATED,
            [Role.HEAD_OF_SECURITY, Role.OPERATOR],
        ),
        (MessageType.CAMERA_STATUS_CHANGED, EVERY_ROLE),
        (MessageType.ANALYTICS_STATUS_CHANGED, EVERY_ROLE),
    ],
)
def test_audience_follows_the_permission_table(
    message_type: MessageType, roles: list[Role]
) -> None:
    # The Administrator gets camera and analytics status only (§9.4).
    assert audience(message_type) == roles


# Camera and analytics status (§9.3)

CAMERA_ID = uuid.UUID("7f3a0000-0000-4000-8000-000000000001")
SEEN = datetime(2026, 12, 4, 8, 59, 30, 250000, tzinfo=UTC)


def of_type(heard: list[dict[str, Any]], message_type: str) -> list[dict[str, Any]]:
    return [message for message in heard if message["type"] == message_type]


async def test_camera_status_is_announced_after_commit(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        await announce_camera_status(
            session,
            camera_id=CAMERA_ID,
            status=CameraStatus.OFFLINE,
            last_seen_at=SEEN,
            changed_at=NOW,
        )
        await settle()
        assert of_type(heard, "camera.status_changed") == []
        await session.commit()
    await settle()

    (message,) = of_type(heard, "camera.status_changed")
    async with sessions() as session:
        rows = list(await session.scalars(select(Notification)))
    assert {row.target_role for row in rows} == set(EVERY_ROLE)
    assert {(row.incident_id, row.kind, row.payload_ref) for row in rows} == {
        (None, NotificationKind.CAMERA_STATUS, "camera.status_changed")
    }
    assert message == {
        "type": "camera.status_changed",
        "message_id": message["message_id"],
        "camera_id": str(CAMERA_ID),
        "status": "offline",
        "last_seen_at": "2026-12-04T08:59:30.250000Z",
        "changed_at": "2026-12-04T09:00:00Z",
        "notifications": {row.target_role.value: str(row.id) for row in rows},
    }
    uuid.UUID(message["message_id"])


async def test_a_never_seen_camera_has_no_last_seen(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        await announce_camera_status(
            session,
            camera_id=CAMERA_ID,
            status=CameraStatus.OFFLINE,
            last_seen_at=None,
            changed_at=NOW,
        )
        await session.commit()
    await settle()

    (message,) = of_type(heard, "camera.status_changed")
    assert message["last_seen_at"] is None


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        (AnalyticsStatus.LOST, AnalyticsLossReason.HEARTBEAT_TIMEOUT),
        (AnalyticsStatus.LOST, AnalyticsLossReason.NODE_OFFLINE),
        # No node at all, e.g. the last one removed.
        (AnalyticsStatus.LOST, NO_HEARTBEAT_YET),
        (AnalyticsStatus.AVAILABLE, None),
    ],
)
async def test_analytics_status_is_announced_after_commit(
    sessions: Sessions,
    heard: list[dict[str, Any]],
    status: AnalyticsStatus,
    reason: AnalyticsLossReason | NoHeartbeatYet | None,
) -> None:
    async with sessions() as session:
        await announce_analytics_status(
            session, status=status, reason=reason, changed_at=NOW
        )
        await session.commit()
    await settle()

    (message,) = of_type(heard, "analytics.status_changed")
    assert {key: message[key] for key in ("status", "reason", "changed_at")} == {
        "status": status.value,
        "reason": reason,
        "changed_at": "2026-12-04T09:00:00Z",
    }
    async with sessions() as session:
        rows = list(await session.scalars(select(Notification)))
    assert sorted(row.target_role for row in rows) == EVERY_ROLE
    assert {(row.incident_id, row.kind) for row in rows} == {
        (None, NotificationKind.ANALYTICS_STATUS)
    }


async def test_rolled_back_status_is_never_announced(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        await announce_analytics_status(
            session,
            status=AnalyticsStatus.LOST,
            reason=AnalyticsLossReason.NODE_OFFLINE,
            changed_at=NOW,
        )
        await session.rollback()
    await settle()

    assert of_type(heard, "analytics.status_changed") == []


@pytest.mark.parametrize(
    ("status", "reason"),
    [
        # Even with no node at all, lost says why (no_heartbeat_yet).
        (AnalyticsStatus.LOST, None),
        (AnalyticsStatus.AVAILABLE, AnalyticsLossReason.HEARTBEAT_TIMEOUT),
        (AnalyticsStatus.AVAILABLE, NO_HEARTBEAT_YET),
    ],
)
async def test_reason_goes_with_lost_only(
    sessions: Sessions,
    status: AnalyticsStatus,
    reason: AnalyticsLossReason | NoHeartbeatYet | None,
) -> None:
    async with sessions() as session:
        with pytest.raises(ValueError, match="reason"):
            await announce_analytics_status(
                session, status=status, reason=reason, changed_at=NOW
            )


@pytest.mark.parametrize(
    "message_type",
    [MessageType.CAMERA_STATUS_CHANGED, MessageType.ANALYTICS_STATUS_CHANGED],
)
async def test_incident_announce_takes_incident_types_only(
    sessions: Sessions, message_type: MessageType
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        with pytest.raises(ValueError, match="not about an incident"):
            await announce(session, message_type, incident)


# Identification (§9.3)


async def test_identification_update_is_a_signal_only(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        participant = Participant(
            incident_id=incident.id,
            run_id="run-1",
            track_id=3,
            confidence=0.9,
            model_version="test-model-1",
            snapshot_ref="snapshots/secret.jpg",
        )
        session.add(participant)
        await session.flush()
        identification = Identification(
            incident_id=incident.id,
            participant_id=participant.id,
            status=IdentificationStatus.NO_MATCH,
            model_version="face-1",
        )
        session.add(identification)
        await announce_identification(session, identification)
        await session.commit()
    await settle()

    (message,) = about(heard, incident)
    assert message["type"] == "identification.updated"
    assert {
        key: message[key]
        for key in ("incident_id", "participant_id", "identification_id", "status")
    } == {
        "incident_id": str(incident.id),
        "participant_id": str(participant.id),
        "identification_id": str(identification.id),
        "status": "no_match",
    }
    assert "secret" not in json.dumps(message)
    async with sessions() as session:
        rows = list(
            await session.scalars(
                select(Notification).where(Notification.incident_id == incident.id)
            )
        )
    assert sorted(row.target_role for row in rows) == [
        Role.HEAD_OF_SECURITY,
        Role.OPERATOR,
    ]
    assert {row.kind for row in rows} == {NotificationKind.IDENTIFICATION_UPDATE}


@pytest.mark.parametrize(
    ("message_type", "rings"),
    [
        (MessageType.INCIDENT_CREATED, True),
        # §9.3: each escalation level rings for the Head of Security too.
        (MessageType.ESCALATION_RAISED, True),
        (MessageType.INCIDENT_UPDATED, False),
        (MessageType.ESCALATION_ACKNOWLEDGED, False),
        (MessageType.SUSPICION_CREATED, False),
    ],
)
async def test_which_messages_ring(
    sessions: Sessions,
    heard: list[dict[str, Any]],
    message_type: MessageType,
    rings: bool,
) -> None:
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, message_type, incident)
        await session.commit()
    await settle()

    (message,) = about(heard, incident)
    assert message["sound"] is rings
