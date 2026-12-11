"""Analytics announcements with real commits (SRS §9.3, §15 F1, T-RES-04).

A NOTIFY is delivered only when its transaction commits, which the
rolled-back db_session never does; and the race below needs two real
transactions.
"""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import asyncpg
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.session import build_engine, create_session_factory
from app.mqtt.heartbeat import parse_heartbeat
from app.services.analytics import apply_heartbeat, mark_silent_nodes_lost
from app.services.realtime import CHANNEL

Sessions = async_sessionmaker[AsyncSession]
RESET_STATE = (
    "UPDATE analytics_state SET status = 'lost', reason = NULL, changed_at = now()"
)
TIMEOUT = 10.0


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
                    text("TRUNCATE cameras, analytics_nodes, notifications CASCADE")
                )
                # The one row is never emptied, only set back to the start.
                await connection.execute(text(RESET_STATE))
        finally:
            await owner.dispose()


@pytest.fixture
async def heard(migrated_db: Settings) -> AsyncIterator[list[dict[str, Any]]]:
    """Every analytics message on the channel, as the API process hears it."""
    url = migrated_db.database_url.set(drivername="postgresql")
    connection = await asyncpg.connect(url.render_as_string(hide_password=False))
    messages: list[dict[str, Any]] = []

    def on_message(*args: Any) -> None:
        message = json.loads(args[3])  # (connection, pid, channel, payload)
        if message.get("type") == "analytics.status_changed":
            messages.append(message)

    await connection.add_listener(CHANNEL, on_message)
    try:
        yield messages
    finally:
        await connection.close()


async def settle() -> None:
    # Notifications travel on another connection; give them a moment.
    await asyncio.sleep(0.2)


def message(node_id: str, status: str) -> bytes:
    fields: dict[str, Any] = {
        "schema_version": "1.0",
        "node_id": node_id,
        "run_id": "run-1",
        "status": status,
    }
    if status == "online":
        fields["sent_at"] = "2026-12-07T09:00:00Z"
    return json.dumps(fields).encode()


async def heartbeat(
    session: AsyncSession, node_id: str, status: str = "online"
) -> None:
    await apply_heartbeat(
        session,
        parse_heartbeat(message(node_id, status)),
        received_at=datetime.now(UTC),
    )


async def nodes_online(sessions: Sessions, *node_ids: str) -> None:
    for node_id in node_ids:
        async with sessions() as session:
            await heartbeat(session, node_id)
            await session.commit()


async def test_silence_is_heard_after_commit_only(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    await nodes_online(sessions, "node-a")
    await settle()
    heard.clear()  # "available" from the first heartbeat
    later = datetime.now(UTC) + timedelta(minutes=1)

    async with sessions() as session:
        await mark_silent_nodes_lost(session, now=later, silence=timedelta(seconds=15))
        await settle()
        assert heard == []  # not before the commit
        await session.commit()
    await settle()

    (lost,) = heard
    assert (lost["status"], lost["reason"]) == ("lost", "heartbeat_timeout")


async def test_rolled_back_loss_is_never_heard(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    await nodes_online(sessions, "node-a")
    await settle()
    heard.clear()

    async with sessions() as session:
        await heartbeat(session, "node-a", "offline")
        await session.rollback()
    await settle()

    assert heard == []


async def test_two_nodes_lost_at_once_are_announced_once(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    # Each transaction changes its own node. Without one order between
    # them, each would see the other node still online and announce "lost":
    # twice. Or, coming back together, neither would announce "available".
    await nodes_online(sessions, "node-a", "node-b")
    await settle()
    heard.clear()

    async with sessions() as first:
        await heartbeat(first, "node-a", "offline")

        async def second() -> None:
            async with sessions() as session:
                await heartbeat(session, "node-b", "offline")
                await session.commit()

        waiting = asyncio.create_task(second())
        await asyncio.sleep(0.3)
        assert not waiting.done()  # really waiting for the first one
        await first.commit()
    await asyncio.wait_for(waiting, TIMEOUT)
    await settle()

    assert [(m["status"], m["reason"]) for m in heard] == [("lost", "node_offline")]


async def test_two_nodes_back_at_once_are_announced_once(
    sessions: Sessions, heard: list[dict[str, Any]]
) -> None:
    await nodes_online(sessions, "node-a", "node-b")
    for node_id in ("node-a", "node-b"):
        async with sessions() as session:
            await heartbeat(session, node_id, "offline")
            await session.commit()
    await settle()
    heard.clear()

    async with sessions() as first:
        await heartbeat(first, "node-a")

        async def second() -> None:
            async with sessions() as session:
                await heartbeat(session, "node-b")
                await session.commit()

        waiting = asyncio.create_task(second())
        await asyncio.sleep(0.3)
        assert not waiting.done()
        await first.commit()
    await asyncio.wait_for(waiting, TIMEOUT)
    await settle()

    assert [(m["status"], m["reason"]) for m in heard] == [("available", None)]
