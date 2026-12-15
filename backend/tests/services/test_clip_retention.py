"""Deleting clips past their retention period (SRS §13.10, OQ-17).

The storage is a stand-in that keeps objects in a dict; test_clip_storage.py
checks the real delete.
"""

import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.storage import ClipStorage, StorageError
from app.db.models import AuditEntry, Camera, Clip, Incident, Notification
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
from app.services import clip_retention
from app.services.clip_retention import ClipSweep, delete_expired_clips

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
PERIOD = timedelta(days=30)
# Its window ended just over the period ago.
EXPIRED = NOW - PERIOD - timedelta(seconds=1)


class FakeStorage(ClipStorage):
    def __init__(
        self,
        error: Exception | None = None,
        on_delete: Callable[[str], Any] | None = None,
    ) -> None:
        super().__init__(
            host="unused", port=1, access_key="key", secret_key="secret-key"
        )
        self.error = error
        self.on_delete = on_delete
        self.objects: dict[str, bytes] = {}
        self.deleted: list[str] = []

    async def delete(self, key: str) -> None:
        self.deleted.append(key)
        if self.on_delete is not None:
            await self.on_delete(key)
        if self.error is not None:
            raise self.error
        self.objects.pop(key, None)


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


@pytest.fixture
def storage() -> FakeStorage:
    return FakeStorage()


MakeClip = Callable[..., Any]


@pytest.fixture
def make_clip(
    db_session: AsyncSession, camera: Camera, storage: FakeStorage
) -> MakeClip:
    async def make(
        *,
        end: datetime = EXPIRED,
        state: ClipRecordState = ClipRecordState.AVAILABLE,
        status: IncidentStatus = IncidentStatus.CONFIRMED,
    ) -> Clip:
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=status,
            camera_id=camera.id,
            occurred_at=end - timedelta(seconds=5),
            created_received_at=end - timedelta(seconds=5),
            model_version="fall-1.0",
            clip_state=(
                ClipState.AVAILABLE
                if state is ClipRecordState.AVAILABLE
                else ClipState.UNAVAILABLE
            ),
        )
        db_session.add(incident)
        await db_session.flush()
        clip = Clip(
            incident_id=incident.id,
            start_at=end - timedelta(seconds=10),
            end_at=end,
            state=state,
            error_code="CLIP_TOO_LARGE" if state is ClipRecordState.ERROR else None,
        )
        if state is ClipRecordState.AVAILABLE:
            clip.location = f"incidents/{incident.id}/clips/{uuid.uuid4()}-1.mp4"
            clip.size_bytes = 1024
            clip.checksum = "sha256:" + "a" * 64
            storage.objects[clip.location] = b"video"
        db_session.add(clip)
        await db_session.flush()
        return clip

    return make


async def sweep(
    factory: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    now: datetime = NOW,
) -> ClipSweep:
    return await delete_expired_clips(factory, storage, now, period=PERIOD)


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


# The procedure


async def test_an_expired_clip_loses_its_file_and_keeps_its_record(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    clip = await make_clip()
    location = clip.location

    result = await sweep(factory, storage)

    assert result == ClipSweep(deleted=1, more=False)
    assert storage.deleted == [location]
    assert storage.objects == {}
    clip, incident = await reloaded(db_session, clip)
    assert clip.state is ClipRecordState.DELETED
    assert (clip.location, clip.size_bytes, clip.checksum) == (None, None, None)
    assert incident.clip_state is ClipState.DELETED


async def test_the_deletion_is_audited(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    clip = await make_clip()

    await sweep(factory, storage)

    [entry] = await entries(db_session)
    assert (entry.actor_id, entry.actor_role) == (None, None)
    assert entry.action == "clip.deleted"
    assert entry.object_id == str(clip.id)
    assert entry.result is AuditResult.SUCCESS
    assert entry.reason == "retention"
    assert entry.access_context == {
        "trigger": "ARCHIVE",
        "incident_id": str(clip.incident_id),
        "end_at": EXPIRED.isoformat(),
        "retention_days": 30,
    }


async def test_the_screens_are_told(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    clip = await make_clip()

    await sweep(factory, storage)

    assert await signals(db_session, clip.incident_id) == [
        Role.HEAD_OF_SECURITY,
        Role.OPERATOR,
    ]


async def test_the_incident_itself_is_not_changed(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    clip = await make_clip(status=IncidentStatus.FALSE_ALARM)

    await sweep(factory, storage)

    _, incident = await reloaded(db_session, clip)
    # A false alarm's clip goes after the same period (decision B).
    assert incident.status is IncidentStatus.FALSE_ALARM
    assert incident.clip_state is ClipState.DELETED


# Which clips


async def test_a_clip_within_its_period_is_kept(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    # Exactly at the limit is not older than it.
    clip = await make_clip(end=NOW - PERIOD)

    result = await sweep(factory, storage)

    assert result == ClipSweep(deleted=0, more=False)
    assert storage.deleted == []
    clip, _ = await reloaded(db_session, clip)
    assert clip.state is ClipRecordState.AVAILABLE


@pytest.mark.parametrize(
    "state",
    [ClipRecordState.PENDING, ClipRecordState.UNAVAILABLE, ClipRecordState.ERROR],
)
async def test_only_available_clips_have_a_file_to_delete(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
    state: ClipRecordState,
) -> None:
    clip = await make_clip(state=state)

    await sweep(factory, storage)

    assert storage.deleted == []
    clip, _ = await reloaded(db_session, clip)
    assert clip.state is state
    assert await entries(db_session) == []


async def test_a_deleted_clip_is_not_deleted_again(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    await make_clip()
    await sweep(factory, storage)

    again = await sweep(factory, storage)

    assert again.deleted == 0
    assert len(storage.deleted) == 1
    assert len(await entries(db_session)) == 1


async def test_oldest_clips_go_first_in_batches(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(clip_retention, "BATCH", 2)
    newest = await make_clip(end=EXPIRED)
    oldest = await make_clip(end=EXPIRED - timedelta(days=2))
    middle = await make_clip(end=EXPIRED - timedelta(days=1))

    first = await sweep(factory, storage)
    second = await sweep(factory, storage)

    assert storage.deleted == [oldest.location, middle.location, newest.location]
    assert first == ClipSweep(deleted=2, more=True)
    assert second == ClipSweep(deleted=1, more=False)


# When the file or the database fails


async def test_a_file_that_cannot_be_deleted_keeps_its_clip(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    storage = FakeStorage(error=StorageError("storage down"))
    clip = await make_clip()

    result = await sweep(factory, storage)

    assert result == ClipSweep(deleted=0, more=False)
    clip, incident = await reloaded(db_session, clip)
    assert clip.state is ClipRecordState.AVAILABLE
    assert clip.location is not None
    assert incident.clip_state is ClipState.AVAILABLE
    assert await entries(db_session) == []


async def test_a_failed_file_ends_the_sweep(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    # The storage is down or refusing: the next clips would only wait out
    # the same time-out, holding up the copying.
    first = await make_clip(end=EXPIRED - timedelta(days=2))
    stuck = await make_clip(end=EXPIRED - timedelta(days=1))
    other = await make_clip()

    async def refuse_second(key: str) -> None:
        if key == stuck.location:
            raise StorageError("refused")

    storage.on_delete = refuse_second

    result = await sweep(factory, storage)

    assert result == ClipSweep(deleted=1, more=False)
    assert storage.deleted == [first.location, stuck.location]
    other, _ = await reloaded(db_session, other)
    assert other.state is ClipRecordState.AVAILABLE


async def test_a_failed_file_does_not_ask_for_more_at_once(
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A full batch picked, but the storage is down: not every tick.
    monkeypatch.setattr(clip_retention, "BATCH", 1)
    await make_clip()
    await make_clip()

    result = await sweep(factory, FakeStorage(error=StorageError("storage down")))

    assert result == ClipSweep(deleted=0, more=False)


async def test_a_clip_failing_with_a_bug_does_not_block_the_others(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # It is the oldest, so it would come first in every sweep.
    stuck = await make_clip(end=EXPIRED - timedelta(days=1))
    other = await make_clip()
    real = clip_retention._mark_deleted

    async def bug_for_stuck(factory: Any, expired: Any, period: timedelta) -> bool:
        if expired.clip_id == stuck.id:
            raise RuntimeError("bug")
        return await real(factory, expired, period)

    monkeypatch.setattr(clip_retention, "_mark_deleted", bug_for_stuck)
    broken: set[uuid.UUID] = set()

    first = await delete_expired_clips(
        factory, storage, NOW, period=PERIOD, broken=broken
    )
    again = await delete_expired_clips(
        factory, storage, NOW, period=PERIOD, broken=broken
    )

    assert first.deleted == 1
    assert broken == {stuck.id}
    # Left out until a restart: not tried again.
    assert again.deleted == 0
    assert storage.deleted == [stuck.location, other.location]
    other, _ = await reloaded(db_session, other)
    assert other.state is ClipRecordState.DELETED


async def test_a_clip_failing_with_a_bug_is_logged(
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    clip = await make_clip()

    async def bug(*args: Any) -> bool:
        raise RuntimeError("bug")

    monkeypatch.setattr(clip_retention, "_mark_deleted", bug)

    result = await sweep(factory, storage)

    assert result.deleted == 0
    assert f"clip {clip.id} not deleted, left until restart" in caplog.text


async def test_a_full_batch_asks_for_more_even_if_one_was_taken_by_another(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A lost race is no reason to wait 10 minutes with a backlog.
    monkeypatch.setattr(clip_retention, "BATCH", 1)
    clip = await make_clip()
    await make_clip()

    async def marked_by_another(key: str) -> None:
        await db_session.execute(
            update(Clip)
            .where(Clip.id == clip.id)
            .values(
                state=ClipRecordState.DELETED,
                location=None,
                size_bytes=None,
                checksum=None,
            )
        )

    storage.on_delete = marked_by_another

    result = await sweep(factory, storage)

    assert result == ClipSweep(deleted=0, more=True)


async def test_a_database_outage_is_raised(
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
) -> None:
    await make_clip()

    async def down(key: str) -> None:
        raise OperationalError("UPDATE ...", {}, Exception("connection lost"))

    with pytest.raises(OperationalError):
        await sweep(factory, FakeStorage(on_delete=down))


async def test_a_clip_whose_file_went_but_not_its_record_is_finished_later(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    # The database failed after the file was deleted: the next sweep deletes
    # the missing file again (harmless) and marks the record.
    clip = await make_clip()
    del storage.objects[clip.location]

    result = await sweep(factory, storage)

    assert result.deleted == 1
    clip, _ = await reloaded(db_session, clip)
    assert clip.state is ClipRecordState.DELETED


async def test_a_clip_changed_meanwhile_is_left_alone(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    # Another worker marked it while this one deleted the file.
    clip = await make_clip()

    async def marked_by_another(key: str) -> None:
        await db_session.execute(
            update(Clip)
            .where(Clip.id == clip.id)
            .values(
                state=ClipRecordState.DELETED,
                location=None,
                size_bytes=None,
                checksum=None,
            )
        )

    storage.on_delete = marked_by_another

    result = await sweep(factory, storage)

    assert result.deleted == 0
    assert await entries(db_session) == []


async def test_a_clip_no_longer_available_meanwhile_is_left_alone(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    # Same location, another state: only an available clip is marked.
    clip = await make_clip()

    async def no_longer_available(key: str) -> None:
        await db_session.execute(
            update(Clip)
            .where(Clip.id == clip.id)
            .values(state=ClipRecordState.UNAVAILABLE)
        )

    storage.on_delete = no_longer_available

    result = await sweep(factory, storage)

    assert result.deleted == 0
    clip, _ = await reloaded(db_session, clip)
    assert clip.state is ClipRecordState.UNAVAILABLE
    assert await entries(db_session) == []


async def test_a_clip_with_another_file_meanwhile_is_left_alone(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_clip: MakeClip,
    storage: FakeStorage,
) -> None:
    clip = await make_clip()

    async def moved(key: str) -> None:
        await db_session.execute(
            update(Clip).where(Clip.id == clip.id).values(location="other.mp4")
        )

    storage.on_delete = moved

    result = await sweep(factory, storage)

    assert result.deleted == 0
    clip, _ = await reloaded(db_session, clip)
    assert (clip.state, clip.location) == (ClipRecordState.AVAILABLE, "other.mp4")
