"""Readiness of the system and its parts (SRS §8.10, §18.6, BE-FR-09)."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config import Settings
from app.db.models import AnalyticsState
from app.db.session import build_engine
from app.domain.analytics import AnalyticsStatus
from app.domain.worker import WorkerName
from app.services import health
from app.services.health import ComponentStatus, Readiness, check_readiness
from app.services.worker_status import save_worker_status

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
OK = ComponentStatus.OK


async def reported(
    session: AsyncSession,
    worker: WorkerName,
    *,
    ago: timedelta = timedelta(seconds=1),
    broker_connected: bool | None = None,
    media_server: bool = True,
    clip_storage: bool = True,
    face_db: bool | None = None,
) -> None:
    if worker is WorkerName.EVENTS and broker_connected is None:
        broker_connected = True
    archive = worker is WorkerName.ARCHIVE
    await save_worker_status(
        session,
        worker,
        started_at=NOW - timedelta(hours=1),
        now=NOW - ago,
        broker_connected=broker_connected,
        media_server_reachable=media_server if archive else None,
        clip_storage_reachable=clip_storage if archive else None,
        face_db_available=face_db if worker is WorkerName.TIMERS else None,
    )


async def analytics_available(session: AsyncSession) -> None:
    state = await session.get(AnalyticsState, 1)
    assert state is not None
    state.status = AnalyticsStatus.AVAILABLE
    await session.flush()


async def test_everything_running_is_ok(db_session: AsyncSession) -> None:
    for worker in WorkerName:
        await reported(db_session, worker)
    await analytics_available(db_session)

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness == Readiness(
        database=OK,
        events_worker=OK,
        broker=OK,
        timers_worker=OK,
        analytics=OK,
        archive_worker=OK,
        media_server=OK,
        clip_storage=OK,
        # No search has run yet: nothing says it is down.
        face_db=OK,
    )
    assert (readiness.ready, readiness.overall) == (True, "ok")


async def test_nothing_reported_yet(db_session: AsyncSession) -> None:
    # Just after the migrations: no worker has run, no ML heartbeat.
    readiness = await check_readiness(db_session, now=NOW)

    assert (readiness.events_worker, readiness.timers_worker) == (
        ComponentStatus.DOWN,
        ComponentStatus.DOWN,
    )
    assert readiness.archive_worker is ComponentStatus.DOWN
    assert readiness.broker is ComponentStatus.UNKNOWN
    assert readiness.analytics is ComponentStatus.LOST
    # Nobody checked them.
    assert (readiness.media_server, readiness.clip_storage, readiness.face_db) == (
        ComponentStatus.UNKNOWN,
        ComponentStatus.UNKNOWN,
        ComponentStatus.UNKNOWN,
    )
    # The API itself works: ready, but degraded.
    assert (readiness.ready, readiness.overall) == (True, "degraded")


@pytest.mark.parametrize(
    ("seconds_ago", "expected"),
    [(14.9, OK), (15, OK), (15.1, ComponentStatus.DOWN), (3600, ComponentStatus.DOWN)],
)
@pytest.mark.parametrize("worker", list(WorkerName))
async def test_a_silent_worker_is_down(
    db_session: AsyncSession,
    worker: WorkerName,
    seconds_ago: float,
    expected: ComponentStatus,
) -> None:
    # Three missed reports of 5 s.
    await reported(db_session, worker, ago=timedelta(seconds=seconds_ago))

    readiness = await check_readiness(db_session, now=NOW)

    assert getattr(readiness, f"{worker.value}_worker") is expected


async def test_broker_disconnected(db_session: AsyncSession) -> None:
    await reported(db_session, WorkerName.EVENTS, broker_connected=False)

    readiness = await check_readiness(db_session, now=NOW)

    assert (readiness.events_worker, readiness.broker) == (
        OK,
        ComponentStatus.DISCONNECTED,
    )
    assert (readiness.ready, readiness.overall) == (True, "degraded")


async def test_broker_unknown_while_the_events_worker_is_down(
    db_session: AsyncSession,
) -> None:
    # Its last report said "connected", but that is a minute old.
    await reported(db_session, WorkerName.EVENTS, ago=timedelta(minutes=1))

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness.broker is ComponentStatus.UNKNOWN


PARTS = [
    "events_worker",
    "broker",
    "timers_worker",
    "analytics",
    "archive_worker",
    "media_server",
    "clip_storage",
    "face_db",
]


@pytest.mark.parametrize("part", PARTS)
async def test_any_part_not_ok_is_degraded(part: str) -> None:
    all_ok = {"database": OK} | dict.fromkeys(PARTS, OK)
    readiness = Readiness(**(all_ok | {part: ComponentStatus.DOWN}))

    assert (readiness.ready, readiness.overall) == (True, "degraded")


async def test_wrong_schema_is_not_ready(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Code newer or older than the database: nothing else is read.
    await reported(db_session, WorkerName.TIMERS)
    monkeypatch.setattr(health, "SCHEMA_REVISION", "0123456789ab")

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness == Readiness(database=ComponentStatus.WRONG_SCHEMA)
    assert readiness.timers_worker is ComponentStatus.UNKNOWN
    assert (readiness.ready, readiness.overall) == (False, "down")


@pytest.mark.parametrize(
    "query",
    [
        # Never migrated: no version table.
        "SELECT version_num FROM no_such_table",
        # Migrated before the app could read it: permission denied.
        "SELECT rolpassword::text FROM pg_authid",
    ],
)
async def test_version_not_readable_is_wrong_schema(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch, query: str
) -> None:
    monkeypatch.setattr(health, "_VERSION", text(query))

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness.database is ComponentStatus.WRONG_SCHEMA


async def test_other_sql_errors_are_bugs(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(health, "_VERSION", text("SELECT 1 / 0"))

    with pytest.raises(Exception, match="division by zero"):
        await check_readiness(db_session, now=NOW)


@pytest.fixture
async def own_session(migrated_db: Settings) -> AsyncIterator[AsyncSession]:
    """A session of its own: a cancelled query must not break db_session."""
    engine = build_engine(migrated_db)
    try:
        async with AsyncSession(engine) as session:
            yield session
    finally:
        await engine.dispose()


async def test_database_not_answering_is_unreachable(
    own_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A hanging database must not hang the health check.
    monkeypatch.setattr(health, "DATABASE_TIMEOUT", 0.2)
    monkeypatch.setattr(health, "_VERSION", text("SELECT pg_sleep(5)::text"))

    readiness = await check_readiness(own_session, now=NOW)

    assert readiness == Readiness(database=ComponentStatus.UNREACHABLE)


async def test_database_down_is_unreachable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Nothing listens on port 1.
    engine = create_async_engine("postgresql+asyncpg://app:secret@127.0.0.1:1/app")
    try:
        async with AsyncSession(engine) as session:
            readiness = await check_readiness(session, now=NOW)
    finally:
        await engine.dispose()

    assert readiness == Readiness(database=ComponentStatus.UNREACHABLE)
    assert (readiness.ready, readiness.overall) == (False, "down")
    assert "health: database not reachable" in caplog.text
    assert "secret" not in caplog.text


# Media server, clip storage, Face DB: as the worker using them sees them


@pytest.mark.parametrize(
    ("media_server", "clip_storage"), [(False, True), (True, False), (False, False)]
)
async def test_archive_worker_reports_what_it_cannot_reach(
    db_session: AsyncSession, media_server: bool, clip_storage: bool
) -> None:
    await reported(
        db_session,
        WorkerName.ARCHIVE,
        media_server=media_server,
        clip_storage=clip_storage,
    )

    readiness = await check_readiness(db_session, now=NOW)

    def expected(reached: bool) -> ComponentStatus:
        return OK if reached else ComponentStatus.UNREACHABLE

    assert (readiness.media_server, readiness.clip_storage) == (
        expected(media_server),
        expected(clip_storage),
    )
    assert readiness.archive_worker is OK
    assert (readiness.ready, readiness.overall) == (True, "degraded")


async def test_an_old_archive_report_tells_nothing(db_session: AsyncSession) -> None:
    # It said "reachable" a minute ago; the worker is down since.
    await reported(db_session, WorkerName.ARCHIVE, ago=timedelta(minutes=1))

    readiness = await check_readiness(db_session, now=NOW)

    assert (readiness.media_server, readiness.clip_storage) == (
        ComponentStatus.UNKNOWN,
        ComponentStatus.UNKNOWN,
    )


@pytest.mark.parametrize(
    ("available", "expected"),
    [(True, OK), (None, OK), (False, ComponentStatus.UNREACHABLE)],
)
async def test_face_db_as_the_searches_saw_it(
    db_session: AsyncSession, available: bool | None, expected: ComponentStatus
) -> None:
    await reported(db_session, WorkerName.TIMERS, face_db=available)

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness.face_db is expected


async def test_face_db_unknown_while_the_timers_worker_is_down(
    db_session: AsyncSession,
) -> None:
    await reported(
        db_session, WorkerName.TIMERS, face_db=True, ago=timedelta(minutes=1)
    )

    readiness = await check_readiness(db_session, now=NOW)

    assert readiness.face_db is ComponentStatus.UNKNOWN
