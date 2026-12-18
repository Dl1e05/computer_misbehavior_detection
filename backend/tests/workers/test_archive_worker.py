"""The archive worker loop against a real database (SRS §13.4, §18.6).

The media server and the storage are patched: tests/archive checks the
real ones.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.archive.media import MediaServer, MediaServerError, Sink, Span
from app.archive.storage import ClipStorage
from app.config import Settings
from app.db.models import Camera, Clip, Incident, WorkerStatus
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Severity,
)
from app.domain.worker import WorkerName
from app.services import clip_retention
from app.services.archive import copy_due_clips
from app.services.clip_retention import ClipSweep
from app.services.media_sync import SyncResult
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


async def archive_report(sessions: Sessions) -> WorkerStatus | None:
    async with sessions() as session:
        return await session.get(WorkerStatus, WorkerName.ARCHIVE)


@pytest.mark.usefixtures("reachable")
async def test_worker_reports_while_a_batch_is_slow(
    migrated_db: Settings, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Slow copies must not make it look down (§18.6).
    async def slow(*args: Any, **kwargs: Any) -> int:
        await asyncio.sleep(60)
        return 0

    monkeypatch.setattr(worker, "copy_due_clips", slow)
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)

    task = asyncio.create_task(worker.run(migrated_db))
    seen: set[datetime] = set()
    try:
        async with asyncio.timeout(TIMEOUT):
            while len(seen) < 3:
                if (status := await archive_report(sessions)) is not None:
                    seen.add(status.reported_at)
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_a_check_that_hangs_counts_as_unreachable(
    migrated_db: Settings,
    sessions: Sessions,
    reachable: dict[str, bool],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def hangs(self: MediaServer) -> bool:
        await asyncio.sleep(60)
        return True

    monkeypatch.setattr(MediaServer, "reachable", hangs)
    monkeypatch.setattr(worker, "CHECK_TIMEOUT", 0.05)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while (status := await archive_report(sessions)) is None:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert (status.media_server_reachable, status.clip_storage_reachable) == (
        False,
        True,
    )


@pytest.mark.usefixtures("reachable")
async def test_a_bug_in_the_reports_stops_the_worker(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bug(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("bug in the report")

    monkeypatch.setattr(worker, "report_running", bug)
    monkeypatch.setattr(worker, "TICK", 0.01)

    with pytest.raises(RuntimeError, match="bug in the report"):
        async with asyncio.timeout(TIMEOUT):
            await worker.run(migrated_db)


@pytest.mark.usefixtures("reachable")
async def test_a_database_outage_only_skips_a_report(
    migrated_db: Settings,
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    real = worker.report_running
    failures = 1

    async def down_once(*args: Any, **kwargs: Any) -> None:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("INSERT ...", {}, Exception("connection lost"))
        await real(*args, **kwargs)

    monkeypatch.setattr(worker, "report_running", down_once)
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while await archive_report(sessions) is None:  # noqa: ASYNC110
                await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert "report not saved" in caplog.text


@pytest.mark.usefixtures("reachable")
async def test_worker_gives_copying_the_real_clock(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    clocks: list[datetime] = []
    done = asyncio.Event()

    async def capture(*args: Any, clock: Any = None, **kwargs: Any) -> int:
        clocks.append(clock())
        done.set()
        return 0

    monkeypatch.setattr(worker, "copy_due_clips", capture)
    before = datetime.now(UTC)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            await done.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert before <= clocks[0] <= datetime.now(UTC)


@pytest.mark.usefixtures("reachable")
async def test_worker_closes_its_clients_when_it_stops(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    closed: list[str] = []
    monkeypatch.setattr(ClipStorage, "close", lambda self: closed.append("storage"))

    async def media_closed(self: MediaServer) -> None:
        closed.append("media")

    monkeypatch.setattr(MediaServer, "aclose", media_closed)
    monkeypatch.setattr(worker, "TICK", 0.01)

    task = asyncio.create_task(worker.run(migrated_db))
    await asyncio.sleep(0.2)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)

    assert sorted(closed) == ["media", "storage"]


# Clip retention (SRS §13.10, OQ-17)


@pytest.fixture
def deleting(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The patched storage's deletes land in the list."""
    deleted: list[str] = []

    async def delete(self: ClipStorage, key: str) -> None:
        deleted.append(key)

    monkeypatch.setattr(ClipStorage, "delete", delete)
    return deleted


async def add_expired_clips(sessions: Sessions, count: int) -> list[Clip]:
    """Available clips whose window ended 31 days ago."""
    end = datetime.now(UTC) - timedelta(days=31)
    clips = []
    async with sessions() as session:
        camera = Camera(
            code="cam-02",
            name="Camera 2",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-02",
        )
        session.add(camera)
        await session.flush()
        for _ in range(count):
            incident = Incident(
                incident_type=IncidentType.FALL,
                severity=Severity.HIGH,
                status=IncidentStatus.CONFIRMED,
                camera_id=camera.id,
                occurred_at=end - timedelta(seconds=5),
                created_received_at=end - timedelta(seconds=5),
                model_version="test-model-1",
                clip_state=ClipState.AVAILABLE,
            )
            session.add(incident)
            await session.flush()
            clip = Clip(
                incident_id=incident.id,
                start_at=end - timedelta(seconds=10),
                end_at=end,
                state=ClipRecordState.AVAILABLE,
                location=f"incidents/{incident.id}/clips/x-1.mp4",
                size_bytes=5,
                checksum="sha256:" + "a" * 64,
            )
            session.add(clip)
            clips.append(clip)
        await session.commit()
    return clips


async def run_until_deleted(
    sessions: Sessions, settings: Settings, clips: list[Clip]
) -> None:
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            for clip in clips:
                while await clip_state(sessions, clip) is not ClipRecordState.DELETED:  # noqa: ASYNC110
                    await asyncio.sleep(0.02)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.usefixtures("reachable")
async def test_worker_deletes_clips_past_their_retention(
    migrated_db: Settings,
    sessions: Sessions,
    deleting: list[str],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    caplog.set_level("INFO", logger=worker.__name__)
    [clip] = await add_expired_clips(sessions, 1)

    await run_until_deleted(sessions, migrated_db, [clip])

    assert deleting == [clip.location]
    assert "retention: deleted 1 clips" in caplog.text


@pytest.mark.usefixtures("reachable", "deleting")
async def test_worker_uses_the_configured_clip_period(
    migrated_db: Settings, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 31 days old, kept for 60.
    monkeypatch.setattr(worker, "TICK", 0.01)
    [clip] = await add_expired_clips(sessions, 1)
    ran = asyncio.Event()
    real = clip_retention.delete_expired_clips

    async def watched(*args: Any, **kwargs: Any) -> ClipSweep:
        result = await real(*args, **kwargs)
        ran.set()
        return result

    monkeypatch.setattr(worker, "delete_expired_clips", watched)
    settings = migrated_db.model_copy(update={"retention_clips_days": 60})
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            await ran.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await clip_state(sessions, clip) is ClipRecordState.AVAILABLE


@pytest.mark.usefixtures("reachable")
async def test_worker_sweeps_clips_every_few_minutes(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On the first tick, then not on every tick.
    monkeypatch.setattr(worker, "TICK", 0.01)
    swept = 0

    async def counting(*args: Any, **kwargs: Any) -> ClipSweep:
        nonlocal swept
        swept += 1
        return ClipSweep(deleted=0, more=False)

    monkeypatch.setattr(worker, "delete_expired_clips", counting)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert swept == 1


@pytest.mark.usefixtures("reachable", "deleting")
async def test_worker_clears_a_clip_backlog_without_waiting(
    migrated_db: Settings, sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "RETENTION_BACKLOG_PAUSE", 0.05)
    monkeypatch.setattr(clip_retention, "BATCH", 1)
    clips = await add_expired_clips(sessions, 3)

    # Far less than RETENTION_SWEEP_EVERY.
    await run_until_deleted(sessions, migrated_db, clips)


@pytest.mark.usefixtures("reachable")
async def test_a_clip_backlog_does_not_take_every_tick(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The copying keeps most of the worker's time.
    monkeypatch.setattr(worker, "TICK", 0.01)
    swept: list[set[Any]] = []

    async def backlog(*args: Any, broken: set[Any], **kwargs: Any) -> ClipSweep:
        swept.append(broken)
        return ClipSweep(deleted=1, more=True)

    monkeypatch.setattr(worker, "delete_expired_clips", backlog)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks, far less than the pause
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert len(swept) == 1


@pytest.mark.usefixtures("reachable")
async def test_worker_keeps_clips_that_failed_with_a_bug_aside(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One set for the worker's life: a clip that failed is not tried again.
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "RETENTION_BACKLOG_PAUSE", 0.01)
    seen: list[set[Any]] = []

    async def backlog(*args: Any, broken: set[Any], **kwargs: Any) -> ClipSweep:
        broken.add(len(seen))
        seen.append(broken)
        return ClipSweep(deleted=0, more=True)

    monkeypatch.setattr(worker, "delete_expired_clips", backlog)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while len(seen) < 2:  # noqa: ASYNC110
                await asyncio.sleep(0.01)
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert seen[0] is seen[1]
    assert {0, 1} <= seen[1]


@pytest.mark.usefixtures("reachable")
async def test_a_broken_clip_sweep_does_not_stop_the_copying(
    migrated_db: Settings,
    sessions: Sessions,
    recording: dict[str, bytes],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)

    async def broken(*args: Any, **kwargs: Any) -> ClipSweep:
        raise RuntimeError("bug in the clip sweep")

    monkeypatch.setattr(worker, "delete_expired_clips", broken)
    clip = await add_due_clip(sessions)

    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            while (  # noqa: ASYNC110
                await clip_state(sessions, clip) is ClipRecordState.PENDING
                or "clip retention sweep failed" not in caplog.text
            ):
                await asyncio.sleep(0.02)
        assert not task.done()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert await clip_state(sessions, clip) is ClipRecordState.AVAILABLE


async def test_a_broken_clip_sweep_is_tried_again_later(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Not on every tick: the same bug would only fill the log.
    async def broken(*args: Any, **kwargs: Any) -> ClipSweep:
        raise RuntimeError("bug in the clip sweep")

    monkeypatch.setattr(worker, "delete_expired_clips", broken)
    storage = ClipStorage(host="unused", port=1, access_key="k", secret_key="secret-k")

    assert await worker.sweep_clips(sessions, storage, timedelta(days=30)) is False


async def test_clip_sweep_waits_out_a_database_outage_like_the_rest(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def down(*args: Any, **kwargs: Any) -> ClipSweep:
        raise OperationalError("SELECT ...", {}, Exception("connection lost"))

    monkeypatch.setattr(worker, "delete_expired_clips", down)
    storage = ClipStorage(host="unused", port=1, access_key="k", secret_key="secret-k")

    with pytest.raises(OperationalError):
        await worker.sweep_clips(sessions, storage, timedelta(days=30))


@pytest.mark.usefixtures("deleting")
async def test_clip_sweep_reports_more(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(clip_retention, "BATCH", 2)
    await add_expired_clips(sessions, 3)
    storage = ClipStorage(host="unused", port=1, access_key="k", secret_key="secret-k")

    first = await worker.sweep_clips(sessions, storage, timedelta(days=30))
    second = await worker.sweep_clips(sessions, storage, timedelta(days=30))

    assert (first, second) == (True, False)


# Camera paths in the media server (services.media_sync)


def media_stub() -> MediaServer:
    return MediaServer(
        playback_url="http://unused:1",
        api_url="http://unused:2",
        user="u",
        password="p",
    )


@pytest.mark.usefixtures("reachable")
async def test_worker_syncs_camera_paths_at_start_then_every_minute(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    synced = 0

    async def counting(*args: Any, **kwargs: Any) -> SyncResult:
        nonlocal synced
        synced += 1
        return SyncResult()

    monkeypatch.setattr(worker, "sync_cameras", counting)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        await asyncio.sleep(0.5)  # dozens of ticks
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert synced == 1


@pytest.mark.usefixtures("reachable")
async def test_worker_syncs_again_after_the_interval(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "MEDIA_SYNC_EVERY", 0.05)
    synced = asyncio.Event()
    count = 0

    async def counting(*args: Any, **kwargs: Any) -> SyncResult:
        nonlocal count
        count += 1
        if count >= 3:
            synced.set()
        return SyncResult()

    monkeypatch.setattr(worker, "sync_cameras", counting)
    task = asyncio.create_task(worker.run(migrated_db))
    try:
        async with asyncio.timeout(TIMEOUT):
            await synced.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def run_syncs(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    results: list[SyncResult | MediaServerError],
) -> list[bool | set[uuid.UUID]]:
    """Runs the worker until it made len(results) syncs, answering each
    with the next result; what it forced each time."""
    monkeypatch.setattr(worker, "TICK", 0.01)
    monkeypatch.setattr(worker, "MEDIA_SYNC_EVERY", 0.05)
    forced: list[bool | set[uuid.UUID]] = []
    done = asyncio.Event()

    async def watching(
        *args: Any, force_logins: bool | set[uuid.UUID], **kwargs: Any
    ) -> SyncResult:
        forced.append(
            force_logins if isinstance(force_logins, bool) else set(force_logins)
        )
        answer = results[min(len(forced), len(results)) - 1]
        if len(forced) >= len(results):
            done.set()
        if isinstance(answer, MediaServerError):
            raise answer
        return answer

    monkeypatch.setattr(worker, "sync_cameras", watching)
    task = asyncio.create_task(worker.run(settings))
    try:
        async with asyncio.timeout(TIMEOUT):
            await done.wait()
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    return forced[: len(results)]


@pytest.mark.usefixtures("reachable")
async def test_logins_are_written_again_until_a_sync_gets_through(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A new stand/cameras.env comes with a restart; not seen by comparing.
    forced = await run_syncs(
        migrated_db,
        monkeypatch,
        [MediaServerError("ConnectError"), SyncResult(), SyncResult(), SyncResult()],
    )

    # Every camera until one sync got through, then none.
    assert forced == [True, True, set(), set()]


@pytest.mark.usefixtures("reachable")
async def test_a_camera_left_unfinished_is_forced_until_it_is_written(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One forced rewrite failing must not lose that camera's new password.
    one, two = uuid.uuid4(), uuid.uuid4()
    forced = await run_syncs(
        migrated_db,
        monkeypatch,
        [
            SyncResult(failed=2, unfinished={one, two}),
            SyncResult(failed=1, unfinished={two}),
            # A camera unfinished now but written before is not forced again.
            SyncResult(failed=1, unfinished={one}),
            SyncResult(),
        ],
    )

    assert forced == [True, {one, two}, {two}, set()]


async def test_the_sync_has_a_time_budget(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    budgets: list[float | None] = []

    async def watching(*args: Any, budget: float | None, **kwargs: Any) -> SyncResult:
        budgets.append(budget)
        return SyncResult()

    monkeypatch.setattr(worker, "sync_cameras", watching)

    await worker.sync_media_paths(sessions, media_stub())

    assert budgets == [worker.MEDIA_SYNC_BUDGET]
    assert worker.MEDIA_SYNC_BUDGET < worker.MEDIA_SYNC_EVERY


async def test_a_media_server_that_is_down_only_skips_a_sync(
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def down(*args: Any, **kwargs: Any) -> SyncResult:
        raise MediaServerError("ConnectError")

    monkeypatch.setattr(worker, "sync_cameras", down)

    # None: it did not run, so nothing counts as written.
    assert await worker.sync_media_paths(sessions, media_stub()) is None
    assert "camera paths not synced: ConnectError" in caplog.text


async def test_a_bug_in_the_sync_does_not_stop_the_worker(
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken(*args: Any, **kwargs: Any) -> SyncResult:
        raise RuntimeError("bug in the sync")

    monkeypatch.setattr(worker, "sync_cameras", broken)

    assert await worker.sync_media_paths(sessions, media_stub()) is None
    assert "camera path sync failed" in caplog.text


async def test_the_sync_waits_out_a_database_outage_like_the_rest(
    sessions: Sessions, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def db_down(*args: Any, **kwargs: Any) -> SyncResult:
        raise OperationalError("SELECT ...", {}, Exception("connection lost"))

    monkeypatch.setattr(worker, "sync_cameras", db_down)

    with pytest.raises(OperationalError):
        await worker.sync_media_paths(sessions, media_stub())


async def test_what_the_sync_changed_is_logged(
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.workers.archive")

    async def changed(*args: Any, **kwargs: Any) -> SyncResult:
        return SyncResult(added=2, replaced=1, deleted=0, failed=1)

    monkeypatch.setattr(worker, "sync_cameras", changed)

    await worker.sync_media_paths(sessions, media_stub())

    assert "camera paths: 2 added, 1 updated, 0 removed, 1 failed" in caplog.text


async def test_a_sync_where_only_paths_failed_is_logged(
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.workers.archive")

    async def failed(*args: Any, **kwargs: Any) -> SyncResult:
        return SyncResult(failed=2)

    monkeypatch.setattr(worker, "sync_cameras", failed)

    await worker.sync_media_paths(sessions, media_stub())

    assert "camera paths: 0 added, 0 updated, 0 removed, 2 failed" in caplog.text


async def test_a_sync_with_nothing_to_do_is_quiet(
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.workers.archive")

    answer = SyncResult()

    async def nothing(*args: Any, **kwargs: Any) -> SyncResult:
        return answer

    monkeypatch.setattr(worker, "sync_cameras", nothing)

    assert await worker.sync_media_paths(sessions, media_stub()) is answer

    assert "camera paths" not in caplog.text
