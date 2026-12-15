"""The archive worker loop against a real database (SRS §13.4, §18.6).

The media server and the storage are patched: tests/archive checks the
real ones.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.archive.media import MediaServer, Sink, Span
from app.archive.storage import ClipStorage
from app.config import Settings
from app.db.models import Camera, Clip, Incident, WorkerStatus
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import (
    ClipRecordState,
    IncidentStatus,
    IncidentType,
    Severity,
)
from app.domain.worker import WorkerName
from app.services.archive import copy_due_clips
from app.workers import archive as worker

TIMEOUT = 10.0
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    # The worker commits for real, so the tables are emptied after.
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text(
                        "TRUNCATE cameras, audit_entries, notifications, "
                        "worker_status CASCADE"
                    )
                )
        finally:
            await owner.dispose()


@pytest.fixture
def reachable(monkeypatch: pytest.MonkeyPatch) -> dict[str, bool]:
    """What the patched media server and storage answer to a health check."""
    answers = {"media": True, "storage": True}

    async def media(self: MediaServer) -> bool:
        return answers["media"]

    async def storage(self: ClipStorage) -> bool:
        return answers["storage"]

    monkeypatch.setattr(MediaServer, "reachable", media)
    monkeypatch.setattr(ClipStorage, "reachable", storage)
    return answers


@pytest.fixture
def recording(monkeypatch: pytest.MonkeyPatch) -> dict[str, bytes]:
    """Every window is recorded; what is stored lands in the dict."""
    stored: dict[str, bytes] = {}

    async def recorded(
        self: MediaServer, path: str, start: datetime, end: datetime
    ) -> list[Span]:
        return [Span(start, end - start)]

    async def download(
        self: MediaServer,
        path: str,
        start: datetime,
        end: datetime,
        into: Sink,
        *,
        max_bytes: int,
    ) -> int:
        into.write(b"video")
        return 5

    async def put(
        self: ClipStorage, key: str, data: Any, size: int, *, content_type: str
    ) -> None:
        stored[key] = data.read()

    monkeypatch.setattr(MediaServer, "recorded", recorded)
    monkeypatch.setattr(MediaServer, "download", download)
    monkeypatch.setattr(ClipStorage, "put", put)
    return stored


async def add_due_clip(sessions: Sessions) -> Clip:
    end = datetime.now(UTC) - timedelta(seconds=10)
    async with sessions() as session:
        camera = Camera(
            code="cam-01",
            name="Camera 1",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-01",
        )
        session.add(camera)
        await session.flush()
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=IncidentStatus.NEW,
            camera_id=camera.id,
            occurred_at=end - timedelta(seconds=5),
            created_received_at=end - timedelta(seconds=5),
            model_version="test-model-1",
        )
        session.add(incident)
        await session.flush()
        clip = Clip(
            incident_id=incident.id, start_at=end - timedelta(seconds=10), end_at=end
        )
        session.add(clip)
        await session.commit()
        return clip


async def clip_state(sessions: Sessions, clip: Clip) -> ClipRecordState:
    async with sessions() as session:
        return (await session.get_one(Clip, clip.id)).state


async def run_until(sessions: Sessions, settings: Settings, clip: Clip) -> None:
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await clip_state(sessions, clip) is ClipRecordState.PENDING:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.usefixtures("reachable")
async def test_worker_copies_due_clips(
    migrated_db: Settings,
    sessions: Sessions,
    recording: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    clip = await add_due_clip(sessions)

    await run_until(sessions, migrated_db, clip)

    assert await clip_state(sessions, clip) is ClipRecordState.AVAILABLE
    assert list(recording.values()) == [b"video"]


@pytest.mark.parametrize(("media", "storage"), [(True, False), (False, True)])
async def test_worker_reports_what_it_reaches(
    migrated_db: Settings,
    sessions: Sessions,
    reachable: dict[str, bool],
    monkeypatch: pytest.MonkeyPatch,
    media: bool,
    storage: bool,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    reachable.update(media=media, storage=storage)
    before = datetime.now(UTC)

    async def report() -> WorkerStatus | None:
        async with sessions() as session:
            return await session.get(WorkerStatus, WorkerName.ARCHIVE)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while (status := await report()) is None:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert before <= status.started_at
    assert (status.media_server_reachable, status.clip_storage_reachable) == (
        media,
        storage,
    )
    assert (status.broker_connected, status.face_db_available) == (None, None)


@pytest.mark.usefixtures("reachable", "recording")
async def test_worker_keeps_going_while_the_database_is_down(
    migrated_db: Settings,
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    failures = 2

    async def down_twice(*args: Any, **kwargs: Any) -> int:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("SELECT ...", {}, Exception("connection lost"))
        return await copy_due_clips(*args, **kwargs)

    monkeypatch.setattr(worker, "copy_due_clips", down_twice)
    clip = await add_due_clip(sessions)

    await run_until(sessions, migrated_db, clip)

    assert await clip_state(sessions, clip) is ClipRecordState.AVAILABLE
    warnings = [r for r in caplog.records if "not reachable" in r.getMessage()]
    assert len(warnings) == 2


@pytest.mark.usefixtures("reachable")
async def test_worker_stops_on_a_bug(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bug(*args: Any, **kwargs: Any) -> int:
        raise RuntimeError("bug outside any single clip")

    monkeypatch.setattr(worker, "copy_due_clips", bug)

    with pytest.raises(RuntimeError, match="bug outside"):
        async with asyncio.timeout(TIMEOUT):
            await worker.run(migrated_db)
