"""Health over HTTP (SRS §8.10, §18.6, D8): anonymous, states only."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.db.models import AnalyticsState
from app.db.session import get_session
from app.domain.analytics import AnalyticsStatus
from app.domain.worker import WorkerName
from app.main import create_app
from app.services import health
from app.services.worker_status import save_worker_status

READY = "/api/v1/health/ready"


async def everything_running(session: AsyncSession) -> None:
    now = datetime.now(UTC)
    started = now - timedelta(hours=1)
    await save_worker_status(
        session,
        WorkerName.EVENTS,
        started_at=started,
        now=now,
        broker_connected=True,
        last_event_at=now,
    )
    await save_worker_status(session, WorkerName.TIMERS, started_at=started, now=now)
    await save_worker_status(
        session,
        WorkerName.ARCHIVE,
        started_at=started,
        now=now,
        media_server_reachable=True,
        clip_storage_reachable=True,
    )
    state = await session.get(AnalyticsState, 1)
    assert state is not None
    state.status = AnalyticsStatus.AVAILABLE
    await session.flush()


async def test_all_ok_without_login(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    await everything_running(db_session)

    response = await client.get(READY)

    assert response.status_code == 200
    # Exactly this: no times, versions, hosts or counts for anonymous callers.
    assert response.json() == {
        "status": "ok",
        "ready": True,
        "components": {
            "database": "ok",
            "events_worker": "ok",
            "timers_worker": "ok",
            "archive_worker": "ok",
            "broker": "ok",
            "analytics": "ok",
            "media_server": "ok",
            "clip_storage": "ok",
            "face_db": "ok",
        },
    }


async def test_workers_down_is_degraded_but_ready(client: AsyncClient) -> None:
    # Nothing has reported: the API still works, so no 503.
    response = await client.get(READY)

    assert response.status_code == 200
    assert response.json() == {
        "status": "degraded",
        "ready": True,
        "components": {
            "database": "ok",
            "events_worker": "down",
            "timers_worker": "down",
            "archive_worker": "down",
            "broker": "unknown",
            "analytics": "lost",
            "media_server": "unknown",
            "clip_storage": "unknown",
            "face_db": "unknown",
        },
    }


async def test_wrong_schema_is_503(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health, "SCHEMA_REVISION", "0123456789ab")

    response = await client.get(READY)

    assert response.status_code == 503
    body = response.json()
    assert (body["status"], body["ready"]) == ("down", False)
    assert body["components"]["database"] == "wrong_schema"


@pytest.fixture
async def no_database() -> AsyncIterator[AsyncClient]:
    app = create_app()
    # Nothing listens on port 1.
    engine = create_async_engine("postgresql+asyncpg://app:secret@127.0.0.1:1/app")

    async def dead_session() -> AsyncIterator[AsyncSession]:
        async with AsyncSession(engine) as session:
            yield session

    app.dependency_overrides[get_session] = dead_session
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client
    finally:
        await engine.dispose()


async def test_database_down_is_503(no_database: AsyncClient) -> None:
    response = await no_database.get(READY)

    assert response.status_code == 503
    assert response.json() == {
        "status": "down",
        "ready": False,
        "components": {
            "database": "unreachable",
            "events_worker": "unknown",
            "timers_worker": "unknown",
            "archive_worker": "unknown",
            "broker": "unknown",
            "analytics": "unknown",
            "media_server": "unknown",
            "clip_storage": "unknown",
            "face_db": "unknown",
        },
    }
    assert "127.0.0.1" not in response.text


async def test_live_needs_no_database(no_database: AsyncClient) -> None:
    # The process is up; whether it can work is /ready's question.
    response = await no_database.get("/api/v1/health/live")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})


async def test_a_timed_out_check_leaves_the_pool_usable(
    live_client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The timeout cancels a query in flight; the request's session is then
    # closed. The connection must not go back to the pool broken.
    monkeypatch.setattr(health, "DATABASE_TIMEOUT", 0.2)
    monkeypatch.setattr(health, "_VERSION", text("SELECT pg_sleep(5)::text"))

    for _ in range(3):  # more than once: the same pooled connection again
        response = await live_client.get(READY)
        assert response.json()["components"]["database"] == "unreachable"

    monkeypatch.undo()
    response = await live_client.get(READY)
    assert response.json()["components"]["database"] == "ok"
