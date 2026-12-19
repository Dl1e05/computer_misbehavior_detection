"""Copying clips into the archive (SRS §13.4, §13.5, §13.8, BE-FR-51).

The media server and the storage are stand-ins here (subclasses with canned
answers); tests/archive checks the real ones, and test_archive_copy.py the
whole way through.
"""

import hashlib
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.media import (
    ClipTooLarge,
    MediaServer,
    MediaServerError,
    NoRecording,
    Sink,
    Span,
)
from app.archive.storage import ClipStorage, StorageError
from app.db.models import AuditEntry, Camera, Clip, Incident, Notification, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
)
from app.domain.notification import NotificationKind
from app.services import archive
from app.services.archive import (
    GIVE_UP_AFTER,
    LEASE,
    RECORDING_LAG,
    RETRY_EVERY,
    copy_due_clips,
)
from app.services.changes import Actor
from app.services.clips import retry_clip

TRIGGER = datetime(2026, 12, 15, 10, 0, tzinfo=UTC)
START = TRIGGER - timedelta(seconds=5)
END = TRIGGER + timedelta(seconds=5)
DUE = END + RECORDING_LAG
LATE = END + GIVE_UP_AFTER
VIDEO = b"\x00\x00\x00\x18ftypisom" + bytes(range(256)) * 40


class FakeMedia(MediaServer):
    """Records the window as told; writes VIDEO as the clip."""

    def __init__(
        self,
        recorded: str = "full",
        *,
        error: Exception | None = None,
        download_error: Exception | None = None,
        on_recorded: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(
            playback_url="http://unused",
            api_url="http://unused",
            user="u",
            password="p",
        )
        self.how = recorded
        self.error = error
        self.download_error = download_error
        self.on_recorded = on_recorded
        self.asked: list[tuple[str, datetime, datetime]] = []

    async def recorded(self, path: str, start: datetime, end: datetime) -> list[Span]:
        self.asked.append((path, start, end))
        if self.on_recorded is not None:
            await self.on_recorded()
        if self.error is not None:
            raise self.error
        return {
            "full": [Span(start, end - start)],
            "half": [Span(start, (end - start) / 2)],
            "none": [],
        }[self.how]

    async def download(
        self,
        path: str,
        start: datetime,
        end: datetime,
        into: Sink,
        *,
        max_bytes: int,
    ) -> int:
        if self.download_error is not None:
            raise self.download_error
        into.write(VIDEO)
        return len(VIDEO)


class FakeStorage(ClipStorage):
    def __init__(
        self, error: Exception | None = None, delete_error: Exception | None = None
    ) -> None:
        super().__init__(
            host="unused", port=1, access_key="key", secret_key="secret-key"
        )
        self.error = error
        self.delete_error = delete_error
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def delete(self, key: str) -> None:
        self.deleted.append(key)
        if self.delete_error is not None:
            raise self.delete_error
        self.objects.pop(key, None)

    async def put(self, key: str, data: Any, size: int, *, content_type: str) -> None:
        if self.error is not None:
            raise self.error
        stored = data.read()
        assert len(stored) == size
        assert content_type == "video/mp4"
        self.objects[key] = stored


@pytest.fixture
async def factory(db_session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    # Joined to the test's transaction; commits only release a savepoint.
    return async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


@pytest.fixture
async def camera(db_session: AsyncSession) -> Camera:
    row = Camera(
        code="cam-07",
        name="Camera 7",
        source_type="rtsp",
        source_ref="rtsp://media-server/cam-07",
    )
    db_session.add(row)
    await db_session.flush()
    return row


MakeClip = Callable[..., Any]


@pytest.fixture
def make_clip(db_session: AsyncSession, camera: Camera) -> MakeClip:
    async def make(
        *, status: IncidentStatus = IncidentStatus.NEW, end: datetime = END
    ) -> Clip:
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=status,
            camera_id=camera.id,
            occurred_at=end - timedelta(seconds=5),
            created_received_at=end - timedelta(seconds=5),
            model_version="fall-1.0",
            **({"measures": "Called the guard"} if status.value == "CLOSED" else {}),
        )
        db_session.add(incident)
        await db_session.flush()
        clip = Clip(
            incident_id=incident.id, start_at=end - timedelta(seconds=10), end_at=end
        )
        db_session.add(clip)
        await db_session.flush()
        return clip

    return make


async def copy(
    factory: async_sessionmaker[AsyncSession],
    now: datetime,
    media: MediaServer | None = None,
    storage: ClipStorage | None = None,
    broken: set[uuid.UUID] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> int:
    return await copy_due_clips(
        factory,
        media or FakeMedia(),
        storage or FakeStorage(),
        now,
        broken=broken,
        clock=clock,
    )


async def reloaded(session: AsyncSession, clip: Clip) -> tuple[Clip, Incident]:
    await session.refresh(clip)
    incident = await session.get_one(Incident, clip.incident_id)
    await session.refresh(incident)
    return clip, incident


async def entries(session: AsyncSession) -> list[AuditEntry]:
    return list(
        await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.object_type == AuditObjectType.CLIP)
            .order_by(AuditEntry.id)
        )
    )


async def signals(session: AsyncSession, incident_id: uuid.UUID) -> list[Role]:
    rows = await session.scalars(
        select(Notification.target_role)
        .where(
            Notification.incident_id == incident_id,
            Notification.kind == NotificationKind.INCIDENT_UPDATE,
        )
        .order_by(Notification.target_role)
    )
    return list(rows)


# When a clip is tried


async def test_not_before_its_window_is_recorded(
    factory: async_sessionmaker[AsyncSession], make_clip: MakeClip
) -> None:
    await make_clip()
    media = FakeMedia()

    assert await copy(factory, DUE - timedelta(microseconds=1), media) == 0
    assert media.asked == []


async def test_the_window_of_its_camera_is_asked_for(
    factory: async_sessionmaker[AsyncSession], make_clip: MakeClip
) -> None:
    clip = await make_clip()
    media = FakeMedia()

    assert await copy(factory, DUE, media) == 1

    assert media.asked == [("cam-07", clip.start_at, clip.end_at)]


async def test_copied_clips_are_not_tried_again(
    factory: async_sessionmaker[AsyncSession], make_clip: MakeClip
) -> None:
    await make_clip()
    await copy(factory, DUE)
    media = FakeMedia()

    assert await copy(factory, DUE + timedelta(hours=1), media) == 0
    assert media.asked == []


# Copied


async def test_a_recorded_window_is_stored(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    clip = await make_clip()
    storage = FakeStorage()

    await copy(factory, DUE, storage=storage)

    clip, incident = await reloaded(db_session, clip)
    # One key per attempt: this was the first.
    key = f"incidents/{incident.id}/clips/{clip.id}-1.mp4"
    assert storage.objects == {key: VIDEO}
    assert (clip.state, clip.location, clip.size_bytes, clip.error_code) == (
        ClipRecordState.AVAILABLE,
        key,
        len(VIDEO),
        None,
    )
    assert clip.checksum == f"sha256:{hashlib.sha256(VIDEO).hexdigest()}"
    assert (clip.attempts, clip.next_attempt_at) == (1, None)
    assert incident.clip_state is ClipState.AVAILABLE
    # §13.5: the incident's status is never the archive's business.
    assert incident.status is IncidentStatus.NEW
    [entry] = await entries(db_session)
    assert (entry.action, entry.result, entry.actor_id, entry.object_id) == (
        "clip.archived",
        AuditResult.SUCCESS,
        None,
        str(clip.id),
    )
    assert entry.access_context == {
        "trigger": "ARCHIVE",
        "incident_id": str(incident.id),
        "attempt": 1,
        "size_bytes": len(VIDEO),
        "complete": True,
    }
    # §9.3: the card hears that the clip is ready.
    assert await signals(db_session, incident.id) == [
        Role.HEAD_OF_SECURITY,
        Role.OPERATOR,
    ]


@pytest.mark.parametrize(
    "status",
    [IncidentStatus.IN_PROGRESS, IncidentStatus.CLOSED, IncidentStatus.FALSE_ALARM],
)
async def test_the_incident_status_stays(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    status: IncidentStatus,
) -> None:
    # A false alarm keeps its clip too (§13.9).
    clip = await make_clip(status=status)

    await copy(factory, DUE)

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, incident.status) == (ClipRecordState.AVAILABLE, status)


# Not recorded yet: tried again


@pytest.mark.parametrize(
    "media",
    [
        FakeMedia("half"),
        FakeMedia("none"),
        FakeMedia(download_error=NoRecording("gone")),
        FakeMedia(error=MediaServerError("down")),
    ],
)
async def test_tried_again_until_the_time_out(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    media: FakeMedia,
) -> None:
    clip = await make_clip()
    now = LATE - timedelta(seconds=1)

    await copy(factory, now, media)

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, clip.attempts, clip.next_attempt_at) == (
        ClipRecordState.PENDING,
        1,
        now + RETRY_EVERY,
    )
    assert incident.clip_state is ClipState.PENDING
    # Waiting is not an event: no audit entry, no message.
    assert await entries(db_session) == []
    assert await signals(db_session, incident.id) == []


async def test_a_storage_down_is_tried_again(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    clip = await make_clip()

    await copy(factory, DUE, storage=FakeStorage(StorageError("down")))

    clip, _ = await reloaded(db_session, clip)
    assert (clip.state, clip.next_attempt_at) == (
        ClipRecordState.PENDING,
        DUE + RETRY_EVERY,
    )


async def test_a_retry_runs_when_due(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    clip = await make_clip()
    await copy(factory, DUE, FakeMedia("half"))

    assert await copy(factory, DUE + RETRY_EVERY - timedelta(microseconds=1)) == 0
    assert await copy(factory, DUE + RETRY_EVERY) == 1

    clip, _ = await reloaded(db_session, clip)
    assert (clip.state, clip.attempts) == (ClipRecordState.AVAILABLE, 2)


# Given up (§13.4 step 4, §13.8)


@pytest.mark.parametrize(
    "media", [FakeMedia("none"), FakeMedia(download_error=NoRecording("gone"))]
)
@pytest.mark.acceptance("T-ARC-02")
async def test_no_recording_at_the_time_out_is_unavailable(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    media: FakeMedia,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clip = await make_clip()

    with caplog.at_level(logging.WARNING):
        await copy(factory, LATE, media)

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, clip.error_code, clip.next_attempt_at, clip.location) == (
        ClipRecordState.UNAVAILABLE,
        None,
        None,
        None,
    )
    # BE-FR-51: shown as unavailable, logged, and the incident stays.
    assert incident.clip_state is ClipState.UNAVAILABLE
    assert incident.status is IncidentStatus.NEW
    assert f"clip {clip.id}" in caplog.text
    [entry] = await entries(db_session)
    assert (entry.action, entry.result, entry.reason) == (
        "clip.failed",
        AuditResult.FAILED,
        "NO_RECORDING",
    )
    assert await signals(db_session, incident.id) != []


async def test_a_gap_at_the_time_out_keeps_what_was_recorded(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    # §13.3: the stream was lost; the clip has what is buffered.
    clip = await make_clip()

    await copy(factory, LATE, FakeMedia("half"))

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, incident.clip_state) == (
        ClipRecordState.AVAILABLE,
        ClipState.AVAILABLE,
    )
    [entry] = await entries(db_session)
    assert entry.access_context["complete"] is False


@pytest.mark.parametrize(
    ("media", "storage", "code"),
    [
        (
            FakeMedia(error=MediaServerError("x")),
            FakeStorage(),
            "MEDIA_SERVER_UNAVAILABLE",
        ),
        (
            FakeMedia(download_error=MediaServerError("x")),
            FakeStorage(),
            "MEDIA_SERVER_UNAVAILABLE",
        ),
        (FakeMedia(), FakeStorage(StorageError("x")), "CLIP_STORAGE_UNAVAILABLE"),
    ],
)
async def test_a_service_down_at_the_time_out_is_an_error(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    media: FakeMedia,
    storage: FakeStorage,
    code: str,
) -> None:
    clip = await make_clip()

    await copy(factory, LATE, media, storage)

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, clip.error_code) == (ClipRecordState.ERROR, code)
    assert incident.clip_state is ClipState.UNAVAILABLE
    [entry] = await entries(db_session)
    assert (entry.result, entry.reason) == (AuditResult.FAILED, code)


async def test_a_clip_too_large_is_an_error_at_once(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    # Asking again gives the same size: no retry.
    clip = await make_clip()

    await copy(factory, DUE, FakeMedia(download_error=ClipTooLarge("x")))

    clip, _ = await reloaded(db_session, clip)
    assert (clip.state, clip.error_code) == (ClipRecordState.ERROR, "CLIP_TOO_LARGE")


# One copy at a time


async def test_a_claimed_clip_waits_for_its_lease(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    # The worker died while copying: tried again once the lease runs out.
    clip = await make_clip()
    await db_session.execute(
        update(Clip)
        .where(Clip.id == clip.id)
        .values(attempts=1, next_attempt_at=DUE + LEASE)
    )

    assert await copy(factory, DUE + LEASE - timedelta(microseconds=1)) == 0
    assert await copy(factory, DUE + LEASE) == 1

    clip, _ = await reloaded(db_session, clip)
    assert (clip.state, clip.attempts) == (ClipRecordState.AVAILABLE, 2)


async def test_an_outlived_attempt_saves_nothing(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # While this copy ran, its lease ran out and another worker claimed it.
    clip = await make_clip()

    async def claimed_again() -> None:
        await db_session.execute(
            update(Clip).where(Clip.id == clip.id).values(attempts=Clip.attempts + 1)
        )

    storage = FakeStorage()

    await copy(factory, DUE, FakeMedia(on_recorded=claimed_again), storage)

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, clip.attempts) == (ClipRecordState.PENDING, 2)
    assert incident.clip_state is ClipState.PENDING
    assert await entries(db_session) == []
    assert "outlived" in caplog.text
    # Its file is not left behind with no record pointing to it.
    assert storage.objects == {}
    assert storage.deleted == [f"incidents/{clip.incident_id}/clips/{clip.id}-1.mp4"]


async def test_an_outlived_retry_keeps_no_file_either(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    # Nothing was stored: nothing to remove.
    clip = await make_clip()

    async def claimed_again() -> None:
        await db_session.execute(
            update(Clip).where(Clip.id == clip.id).values(attempts=Clip.attempts + 1)
        )

    storage = FakeStorage()
    await copy(factory, DUE, FakeMedia("half", on_recorded=claimed_again), storage)

    assert storage.deleted == []


async def test_a_file_whose_save_failed_is_removed(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The database went away between the copy and its save.
    await make_clip()

    async def down(*args: Any, **kwargs: Any) -> bool:
        raise OperationalError("UPDATE ...", {}, ConnectionRefusedError())

    monkeypatch.setattr(archive, "_save", down)
    storage = FakeStorage()

    with pytest.raises(OperationalError):
        await copy(factory, DUE, storage=storage)

    assert (storage.objects, len(storage.deleted)) == ({}, 1)


async def test_a_file_not_removed_is_logged_not_raised(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clip = await make_clip()

    async def claimed_again() -> None:
        await db_session.execute(
            update(Clip).where(Clip.id == clip.id).values(attempts=Clip.attempts + 1)
        )

    storage = FakeStorage(delete_error=StorageError("clip storage failed: x"))

    assert await copy(factory, DUE, FakeMedia(on_recorded=claimed_again), storage) == 1

    assert f"clip {clip.id}: file of attempt 1 not removed" in caplog.text


async def test_each_clip_is_judged_at_its_own_time(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    # A batch that takes long: the later clip gets a full lease and is
    # judged late by the real time, not by when the batch started.
    first = await make_clip(end=END - timedelta(seconds=1))
    second = await make_clip()
    times = iter(
        [
            DUE,  # first: claim
            DUE,  # copy
            DUE,  # save
            LATE + timedelta(seconds=1),  # second: claim
            LATE + timedelta(seconds=1),  # copy: past its deadline
            LATE + timedelta(seconds=1),  # save
        ]
    )

    await copy(factory, DUE, FakeMedia("none"), clock=lambda: next(times))

    first, _ = await reloaded(db_session, first)
    second, _ = await reloaded(db_session, second)
    # The first was not late yet: tried again later.
    assert (first.state, first.next_attempt_at) == (
        ClipRecordState.PENDING,
        DUE + RETRY_EVERY,
    )
    # The second was: given up at once.
    assert second.state is ClipRecordState.UNAVAILABLE


async def test_a_bug_in_one_clip_does_not_stop_the_others(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = await make_clip(end=END - timedelta(seconds=1))
    second = await make_clip()
    real = archive.copy_clip
    calls = 0

    async def broken_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("bug")
        return await real(*args, **kwargs)

    monkeypatch.setattr(archive, "copy_clip", broken_once)
    broken: set[uuid.UUID] = set()

    assert await copy(factory, DUE, broken=broken) == 1

    assert broken == {first.id}
    second, _ = await reloaded(db_session, second)
    assert second.state is ClipRecordState.AVAILABLE
    assert f"clip {first.id} failed" in caplog.text
    # Left out of later rounds.
    assert await copy(factory, DUE + LEASE, broken=broken) == 0


async def test_a_database_outage_is_raised(
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await make_clip()

    async def down(*args: Any, **kwargs: Any) -> Any:
        raise OperationalError("SELECT ...", {}, ConnectionRefusedError())

    monkeypatch.setattr(archive, "copy_clip", down)

    with pytest.raises(OperationalError):
        await copy(factory, DUE)


# After a retry by the Head of Security (§13.8)


async def retried(db_session: AsyncSession, clip: Clip, now: datetime) -> None:
    head = User(
        login=f"hos-{uuid.uuid4().hex[:6]}",
        password_hash="x",
        role=Role.HEAD_OF_SECURITY,
    )
    db_session.add(head)
    await db_session.flush()
    await retry_clip(
        db_session,
        clip.incident_id,
        actor=Actor(id=head.id, role=head.role, request_id=None),
        now=now,
    )
    await db_session.flush()


@pytest.mark.parametrize(
    ("media", "state"),
    [
        (FakeMedia(), ClipRecordState.AVAILABLE),
        # Long past its window: one try, no waiting.
        (FakeMedia("none"), ClipRecordState.UNAVAILABLE),
    ],
)
async def test_a_retried_clip_is_tried_once_at_once(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    media: FakeMedia,
    state: ClipRecordState,
) -> None:
    clip = await make_clip()
    await copy(factory, LATE, FakeMedia("none"))
    later = LATE + timedelta(hours=1)
    await retried(db_session, clip, later)

    assert await copy(factory, later, media) == 1

    clip, incident = await reloaded(db_session, clip)
    assert (clip.state, clip.attempts) == (state, 2)
    assert incident.clip_state is (
        ClipState.AVAILABLE
        if state is ClipRecordState.AVAILABLE
        else ClipState.UNAVAILABLE
    )
