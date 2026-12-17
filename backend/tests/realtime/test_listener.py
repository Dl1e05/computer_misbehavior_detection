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
from app.domain.analytics import AnalyticsLossReason, AnalyticsStatus
from app.domain.camera import CameraSourceType
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.realtime import listener as listener_module
from app.realtime.hub import Client, Hub
from app.realtime.listener import Listener, listen_dsn
from app.services.realtime import (
    MessageType,
    announce,
    announce_analytics_status,
    announce_logout,
)

DELIVERED_AT = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
TIMEOUT = 10.0
SESSION = "hash-of-the-operator-session"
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
                    text("TRUNCATE cameras, audit_entries, notifications CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def operator(
    sessions: Sessions, migrated_db: Settings
) -> AsyncIterator[tuple[Client, Listener]]:
    """A running listener with one connected Operator client."""
    hub = Hub()
    client = Client(user_id=uuid.uuid4(), role=Role.OPERATOR, session=SESSION)
    hub.add(client)
    listener = Listener(
        hub, listen_dsn(migrated_db), sessions, clock=lambda: DELIVERED_AT
    )
    task = asyncio.create_task(listener.run())
    try:
        async with asyncio.timeout(TIMEOUT):
            await listener.connected.wait()
        yield client, listener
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


async def arrival(client: Client) -> dict[str, Any]:
    """The next message queued for the client."""
    async with asyncio.timeout(TIMEOUT):
        return await client.outbox.get()


async def kill_listener_connection(settings: Settings) -> None:
    """What the listener sees when the database restarts."""
    owner = create_async_engine(settings.migration_database_url)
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


async def reconnected(listener: Listener, before: int) -> None:
    # A counter, not `connected` being cleared: the reconnect can be quicker
    # than any check for the short moment in between.
    async with asyncio.timeout(TIMEOUT):
        while listener.connections == before:  # noqa: ASYNC110
            await asyncio.sleep(0.01)
        await listener.connected.wait()


async def test_committed_change_reaches_the_client(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    client, _ = operator
    incident = await change(sessions)

    message = await arrival(client)

    assert message["type"] == "incident.created"
    assert message["payload"]["incident_id"] == str(incident.id)
    assert message["sequence"] == 1


async def test_delivery_is_logged_for_the_roles_reached(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    # Only an Operator is connected: the Head of Security's row stays open.
    client, _ = operator
    await change(sessions)
    await arrival(client)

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


async def test_status_reaches_the_administrator_too(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    # The only realtime messages the Administrator gets (§9.4).
    client, listener = operator
    admin = Client(user_id=uuid.uuid4(), role=Role.ADMINISTRATOR, session="adm")
    listener._hub.add(admin)
    async with sessions() as session:
        await announce_analytics_status(
            session,
            status=AnalyticsStatus.LOST,
            reason=AnalyticsLossReason.HEARTBEAT_TIMEOUT,
            changed_at=DELIVERED_AT,
        )
        await session.commit()

    for receiver in (client, admin):
        message = await arrival(receiver)
        assert message["type"] == "analytics.status_changed"
        assert message["payload"]["status"] == "lost"

    async def logged() -> dict[Role, datetime | None]:
        async with sessions() as session:
            rows = await session.scalars(select(Notification))
            return {row.target_role: row.delivered_at for row in rows}

    async with asyncio.timeout(TIMEOUT):
        while None in (  # noqa: ASYNC110
            (await logged()).get(Role.OPERATOR),
            (await logged()).get(Role.ADMINISTRATOR),
        ):
            await asyncio.sleep(0.05)
    # No Head of Security connected: that row stays open.
    assert await logged() == {
        Role.OPERATOR: DELIVERED_AT,
        Role.ADMINISTRATOR: DELIVERED_AT,
        Role.HEAD_OF_SECURITY: None,
    }


async def test_rolled_back_change_never_arrives(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    client, _ = operator
    await change(sessions, commit=False)
    committed = await change(sessions)

    # The committed one arrives; the rolled-back one, sent first, never.
    message = await arrival(client)
    assert message["payload"]["incident_id"] == str(committed.id)
    assert client.outbox.empty()


async def test_message_not_understood_is_skipped(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    client, _ = operator
    async with sessions() as session:
        await session.execute(text("SELECT pg_notify('realtime', 'not json')"))
        await session.execute(text("SELECT pg_notify('realtime', '[1, 2]')"))
        await session.commit()
    incident = await change(sessions)

    message = await arrival(client)
    assert message["payload"]["incident_id"] == str(incident.id)


async def test_listener_comes_back_and_tells_clients_to_resync(
    sessions: Sessions,
    operator: tuple[Client, Listener],
    migrated_db: Settings,
) -> None:
    # Changes committed while it was away were not heard: clients refetch.
    client, listener = operator
    before = listener.connections

    await kill_listener_connection(migrated_db)
    await reconnected(listener, before)
    incident = await change(sessions)

    resync = await arrival(client)
    assert resync["type"] == "resync"
    assert resync["sequence"] == 1
    message = await arrival(client)
    assert message["payload"]["incident_id"] == str(incident.id)
    assert message["sequence"] == 2


async def test_logout_closes_that_session_at_once(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    client, _ = operator
    async with sessions() as session:
        await announce_logout(session, "another-session")
        await announce_logout(session, SESSION)
        await session.commit()

    async with asyncio.timeout(TIMEOUT):
        await client.closing.wait()
    assert client.close_code == 4401


async def test_logout_rolled_back_closes_nothing(
    sessions: Sessions, operator: tuple[Client, Listener]
) -> None:
    client, _ = operator
    async with sessions() as session:
        await announce_logout(session, SESSION)
        await session.rollback()
    await change(sessions)

    await arrival(client)
    assert client.close_code is None


async def test_listener_survives_a_bug(
    sessions: Sessions,
    operator: tuple[Client, Listener],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A dead listener would end every alarm: a bug is logged, it goes on.
    client, listener = operator
    monkeypatch.setattr(listener_module, "FIRST_DELAY", 0.01)
    before = listener.connections
    real = listener.handle
    calls = 0

    async def broken_once(payload: str) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("a bug")
        await real(payload)

    monkeypatch.setattr(listener, "handle", broken_once)
    await change(sessions)  # hits the bug
    await reconnected(listener, before)
    incident = await change(sessions)

    messages = [await arrival(client), await arrival(client)]
    assert [m["type"] for m in messages] == ["resync", "incident.created"]
    assert messages[1]["payload"]["incident_id"] == str(incident.id)
