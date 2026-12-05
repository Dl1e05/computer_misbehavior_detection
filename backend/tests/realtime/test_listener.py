"""The listener: committed changes reach the hub, and it survives restarts.

Real connections: a NOTIFY travels only when its transaction really commits.
"""

import asyncio
import contextlib
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import Camera, Incident, Notification
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.realtime.hub import Client, Hub
from app.realtime.listener import Listener, listen_dsn
from app.services.realtime import MessageType, announce

DELIVERED_AT = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
TIMEOUT = 10.0
Sessions = async_sessionmaker[AsyncSession]


class FakeSender:
    def __init__(self) -> None:
        self.sent: list[dict[str, Any]] = []
        self.arrived = asyncio.Event()

    async def send_json(self, data: Any) -> None:
        self.sent.append(data)
        self.arrived.set()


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
async def operator(
    sessions: Sessions, migrated_db: Settings
) -> AsyncIterator[tuple[FakeSender, Listener]]:
    """A running listener with one connected Operator client."""
    hub = Hub()
    sender = FakeSender()
    hub.add(Client(sender=sender, user_id=uuid.uuid4(), role=Role.OPERATOR))
    listener = Listener(
        hub, listen_dsn(migrated_db), sessions, clock=lambda: DELIVERED_AT
    )
    task = asyncio.create_task(listener.run())
    try:
        async with asyncio.timeout(TIMEOUT):
            await listener.connected.wait()
        yield sender, listener
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


async def change(
    sessions: Sessions,
    message_type: MessageType = MessageType.INCIDENT_CREATED,
    *,
    commit: bool = True,
) -> Incident:
    async with sessions() as session:
        camera = Camera(
            code=f"cam-{uuid.uuid4().hex[:6]}",
            name="Camera",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media/cam",
        )
        session.add(camera)
        await session.flush()
        incident = Incident(
            incident_type=IncidentType.FIRE,
            severity=Severity.CRITICAL,
            status=IncidentStatus.NEW,
            camera_id=camera.id,
            occurred_at=DELIVERED_AT,
            created_received_at=DELIVERED_AT,
            model_version="test-model-1",
        )
        session.add(incident)
        await session.flush()
        await announce(session, message_type, incident)
        if commit:
            await session.commit()
        else:
            await session.rollback()
        return incident


async def arrival(sender: FakeSender) -> dict[str, Any]:
    async with asyncio.timeout(TIMEOUT):
        await sender.arrived.wait()
    sender.arrived.clear()
    return sender.sent[-1]


async def test_committed_change_reaches_the_client(
    sessions: Sessions, operator: tuple[FakeSender, Listener]
) -> None:
    sender, _ = operator
    incident = await change(sessions)

    message = await arrival(sender)

    assert message["type"] == "incident.created"
    assert message["payload"]["incident_id"] == str(incident.id)
    assert message["sequence"] == 1


async def test_delivery_is_logged_for_the_roles_reached(
    sessions: Sessions, operator: tuple[FakeSender, Listener]
) -> None:
    # Only an Operator is connected: the Head of Security's row stays open.
    sender, _ = operator
    await change(sessions)
    await arrival(sender)

    async def logged() -> dict[Role, datetime | None]:
        async with sessions() as session:
            rows = await session.scalars(select(Notification))
            return {row.target_role: row.delivered_at for row in rows}

    async with asyncio.timeout(TIMEOUT):
        while (await logged()).get(Role.OPERATOR) is None:  # noqa: ASYNC110
            await asyncio.sleep(0.05)
    assert await logged() == {
        Role.OPERATOR: DELIVERED_AT,
        Role.HEAD_OF_SECURITY: None,
    }


async def test_rolled_back_change_never_arrives(
    sessions: Sessions, operator: tuple[FakeSender, Listener]
) -> None:
    sender, _ = operator
    await change(sessions, commit=False)
    committed = await change(sessions)

    # The committed one arrives; the rolled-back one, sent first, never.
    message = await arrival(sender)
    assert message["payload"]["incident_id"] == str(committed.id)
    assert len(sender.sent) == 1


async def test_message_not_understood_is_skipped(
    sessions: Sessions, operator: tuple[FakeSender, Listener]
) -> None:
    sender, _ = operator
    async with sessions() as session:
        await session.execute(text("SELECT pg_notify('realtime', 'not json')"))
        await session.execute(text("SELECT pg_notify('realtime', '[1, 2]')"))
        await session.commit()
    incident = await change(sessions)

    message = await arrival(sender)
    assert message["payload"]["incident_id"] == str(incident.id)


async def test_listener_comes_back_after_its_connection_is_killed(
    sessions: Sessions,
    operator: tuple[FakeSender, Listener],
    migrated_db: Settings,
) -> None:
    # A database restart, as seen by the listener.
    sender, listener = operator
    before = listener.connections
    owner = create_async_engine(migrated_db.migration_database_url)
    try:
        async with owner.begin() as connection:
            killed = await connection.scalar(
                text(
                    "SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity "
                    "WHERE query LIKE 'LISTEN%'"
                )
            )
    finally:
        await owner.dispose()
    assert killed == 1

    # A counter, not `connected` being cleared: the reconnect can be quicker
    # than any check for the short moment in between.
    async with asyncio.timeout(TIMEOUT):
        while listener.connections == before:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await listener.connected.wait()
    incident = await change(sessions)

    message = await arrival(sender)
    assert message["payload"]["incident_id"] == str(incident.id)
