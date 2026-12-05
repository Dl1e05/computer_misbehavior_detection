"""One heartbeat message in: applied, or logged and dropped; never raises."""

import json
import logging
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AnalyticsNode
from app.domain.analytics import AnalyticsNodeStatus
from app.mqtt.consumer import HeartbeatMessageHandler

RECEIVED_AT = datetime(2026, 12, 5, 9, 0, 0, tzinfo=UTC)
TOPIC = "videoanalytics/v1/ml/ml-node-1/heartbeat"
SECRET = "secret-model-7c1e"


def payload(**changes: Any) -> bytes:
    return json.dumps(
        {
            "schema_version": "1.0",
            "node_id": "ml-node-1",
            "run_id": "run-1",
            "status": "online",
            "sent_at": "2026-12-05T09:00:00.000Z",
            "model_version": SECRET,
        }
        | changes
    ).encode()


@pytest.fixture
async def handler(db_session: AsyncSession) -> HeartbeatMessageHandler:
    # Sessions join the test's transaction, so their commits only release a
    # savepoint and the test still rolls everything back.
    factory = async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    return HeartbeatMessageHandler(factory)


async def stored(session: AsyncSession) -> AnalyticsNode | None:
    session.expire_all()
    return await session.get(AnalyticsNode, "ml-node-1")


async def test_heartbeat_is_applied_and_committed(
    handler: HeartbeatMessageHandler,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="app.mqtt.consumer"):
        await handler.handle(TOPIC, payload(), RECEIVED_AT)

    node = await stored(db_session)
    assert node is not None
    assert node.status is AnalyticsNodeStatus.ONLINE
    assert node.last_seen_at == RECEIVED_AT
    assert "analytics node ml-node-1 is online" in caplog.text


@pytest.mark.parametrize(
    "raw",
    [b"{", payload(status="busy"), payload(model_version="x" * 200 + SECRET)],
)
async def test_invalid_heartbeat_is_dropped(
    handler: HeartbeatMessageHandler,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    raw: bytes,
) -> None:
    with caplog.at_level(logging.WARNING, logger="app.mqtt.consumer"):
        await handler.handle(TOPIC, raw, RECEIVED_AT)

    assert await stored(db_session) is None
    assert "heartbeat dropped, invalid fields: " in caplog.text
    assert f"topic={TOPIC}" in caplog.text
    assert SECRET not in caplog.text


@pytest.mark.parametrize(
    "topic",
    [
        "videoanalytics/v1/ml/ml-node-2/heartbeat",
        "videoanalytics/v1/ml/ml-node-1/other",
    ],
)
async def test_node_must_match_the_topic(
    handler: HeartbeatMessageHandler,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    topic: str,
) -> None:
    # Otherwise one node could mark another as online or lost.
    with caplog.at_level(logging.WARNING, logger="app.mqtt.consumer"):
        await handler.handle(topic, payload(), RECEIVED_AT)

    assert await stored(db_session) is None
    assert "node_id differs from the topic" in caplog.text


@pytest.mark.parametrize(
    "error",
    [
        OperationalError("UPDATE x", {"model_version": SECRET}, Exception("gone")),
        IntegrityError("INSERT x", {"model_version": SECRET}, Exception("dup")),
        RuntimeError("bug"),
    ],
    ids=["database-down", "integrity", "bug"],
)
async def test_failure_is_logged_not_raised(
    handler: HeartbeatMessageHandler,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    async def fails(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr("app.mqtt.consumer.apply_heartbeat", fails)

    with caplog.at_level(logging.ERROR, logger="app.mqtt.consumer"):
        await handler.handle(TOPIC, payload(), RECEIVED_AT)

    assert "heartbeat not saved" in caplog.text
    assert "node=ml-node-1" in caplog.text
    # SQL errors are logged without their parameters.
    assert SECRET not in caplog.text
    assert await stored(db_session) is None
