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
from app.db.models import Camera, Incident, Notification
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind
from app.services.realtime import CHANNEL, MessageType, announce, audience

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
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
                    text("TRUNCATE cameras, audit_entries CASCADE")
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
        assert heard == []  # not before the commit
        await session.commit()
    await settle()

    (message,) = heard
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

    assert heard == []


async def test_message_carries_no_content(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    # It names the change; details are read over REST (§9.4).
    async with sessions() as session:
        incident = await new_incident(session)
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
    await settle()

    (message,) = heard
    assert set(message) == {
        "type",
        "incident_id",
        "version",
        "status",
        "incident_type",
        "severity",
        "camera_id",
        "sound",
        "notifications",
    }
    assert "secret" not in json.dumps(message)
    assert message["sound"] is False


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
    (message,) = heard
    assert message["notifications"] == {"HEAD_OF_SECURITY": str(row.id)}


@pytest.mark.parametrize(
    ("message_type", "roles"),
    [
        (MessageType.SUSPICION_CREATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.SUSPICION_RESOLVED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.INCIDENT_CREATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.INCIDENT_UPDATED, [Role.HEAD_OF_SECURITY, Role.OPERATOR]),
        (MessageType.ESCALATION_RAISED, [Role.HEAD_OF_SECURITY]),
    ],
)
def test_audience_follows_the_permission_table(
    message_type: MessageType, roles: list[Role]
) -> None:
    # The Administrator never gets an incident message (§9.4).
    assert audience(message_type) == roles
