"""The clip storage check (SRS §18.5) against the real MinIO."""

import hashlib
import io
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.conftest import MakeCamera

from app.archive.storage import ClipStorage, StorageError
from app.config import Settings
from app.db.models import AuditEntry, Camera, Clip, Incident
from app.domain.audit import AuditResult
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Severity,
)
from app.ops import check_clips as command
from app.services import clip_check
from app.services.clip_check import ClipCheck, Problem, check_clips

NOW = datetime.now(UTC)
RETENTION = timedelta(days=30)
DATA = b"\x00\x00\x00\x18ftypisom" + b"clip" * 5000


@pytest.fixture
async def sessions(db_session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


@pytest.fixture
async def camera(make_camera: MakeCamera) -> Camera:
    return await make_camera(f"cam-{uuid.uuid4().hex[:6]}")


async def available_clip(
    db_session: AsyncSession,
    storage: ClipStorage,
    camera: Camera,
    *,
    stored: bytes | None = DATA,
    recorded: bytes = DATA,
    end_at: datetime = NOW,
) -> Clip:
    """A clip archived as `recorded`, with `stored` in the storage (None:
    no file)."""
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.CONFIRMED,
        camera_id=camera.id,
        occurred_at=end_at - timedelta(seconds=5),
        created_received_at=end_at - timedelta(seconds=5),
        model_version="fall-1.0",
        clip_state=ClipState.AVAILABLE,
    )
    db_session.add(incident)
    await db_session.flush()
    key = f"incidents/{incident.id}/clips/{uuid.uuid4()}-1.mp4"
    clip = Clip(
        incident_id=incident.id,
        start_at=end_at - timedelta(seconds=10),
        end_at=end_at,
        state=ClipRecordState.AVAILABLE,
        location=key,
        size_bytes=len(recorded),
        checksum=f"sha256:{hashlib.sha256(recorded).hexdigest()}",
    )
    db_session.add(clip)
    await db_session.flush()
    if stored is not None:
        await storage.put(
            key, io.BytesIO(stored), len(stored), content_type="video/mp4"
        )
    return clip


async def run(
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    *,
    apply: bool = False,
) -> ClipCheck:
    return await check_clips(sessions, storage, NOW, retention=RETENTION, apply=apply)


async def test_a_clip_in_order_is_found_so(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    clip = await available_clip(db_session, storage, camera)

    result = await run(sessions, storage)

    assert result.checked >= 1
    assert clip.id not in result.missing + result.damaged + result.due_for_retention
    assert clip.location not in result.orphans


async def test_a_missing_file_is_found_and_nothing_changes(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    clip = await available_clip(db_session, storage, camera, stored=None)

    result = await run(sessions, storage)

    assert clip.id in result.missing
    assert result.marked == []
    await db_session.refresh(clip)
    assert clip.state is ClipRecordState.AVAILABLE


@pytest.mark.parametrize(
    "stored",
    [
        DATA[:-1],  # another size
        DATA[:-4] + b"XXXX",  # the same size, other bytes
    ],
)
async def test_a_damaged_file_is_found(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    stored: bytes,
) -> None:
    clip = await available_clip(db_session, storage, camera, stored=stored)

    result = await run(sessions, storage)

    assert clip.id in result.damaged
    assert clip.id not in result.missing


async def test_a_file_nobody_points_to_is_counted_and_kept(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    key = f"incidents/{uuid.uuid4()}/clips/{uuid.uuid4()}-1.mp4"
    await storage.put(key, io.BytesIO(b"left over"), 9, content_type="video/mp4")

    result = await run(sessions, storage, apply=True)

    assert key in result.orphans
    assert await storage.size_of(key) == 9


async def test_a_file_of_a_clip_that_is_not_available_is_no_orphan(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    clip = await available_clip(db_session, storage, camera)
    clip.state = ClipRecordState.UNAVAILABLE
    await db_session.flush()

    result = await run(sessions, storage)

    assert clip.location not in result.orphans
    assert clip.id not in result.missing + result.damaged


async def entries_for(db_session: AsyncSession, clip: Clip) -> list[AuditEntry]:
    return list(
        (
            await db_session.scalars(
                select(AuditEntry).where(AuditEntry.object_id == str(clip.id))
            )
        ).all()
    )


@pytest.mark.parametrize(
    ("stored", "reason"),
    [(None, Problem.MISSING), (DATA[:-1], Problem.DAMAGED)],
    ids=["missing", "damaged"],
)
async def test_apply_marks_the_clip_unavailable_with_the_reason(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    stored: bytes | None,
    reason: Problem,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    announced: list[uuid.UUID] = []

    async def announce(session: AsyncSession, kind: object, incident: Incident) -> None:
        announced.append(incident.id)

    monkeypatch.setattr(clip_check, "announce", announce)
    clip = await available_clip(db_session, storage, camera, stored=stored)
    location = clip.location

    result = await run(sessions, storage, apply=True)

    assert clip.id in result.marked
    await db_session.refresh(clip)
    incident = await db_session.get(Incident, clip.incident_id)
    assert incident is not None
    await db_session.refresh(incident)
    # Reported, not removed: the record stays, as an unavailable clip is,
    # without a file. A damaged one is deleted: neither the retention sweep
    # (available clips only) nor a retry (a new file) would ever take it.
    assert clip.state is ClipRecordState.UNAVAILABLE
    assert (clip.location, clip.size_bytes, clip.checksum) == (None, None, None)
    assert location is not None
    assert await storage.size_of(location) is None
    assert clip.error_code is None
    assert incident.clip_state is ClipState.UNAVAILABLE
    [entry] = await entries_for(db_session, clip)
    assert (entry.action, entry.result, entry.reason) == (
        "clip.unavailable",
        AuditResult.FAILED,
        reason.value,
    )
    assert entry.actor_id is None
    assert entry.access_context == {
        "trigger": "CLIP_CHECK",
        "incident_id": str(clip.incident_id),
    }
    assert announced == [clip.incident_id]


async def test_a_clip_past_retention_is_left_to_the_sweep(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    # The sweep deletes the file first, then the record: in between it
    # looks missing, and must not be marked unavailable.
    clip = await available_clip(
        db_session,
        storage,
        camera,
        stored=None,
        end_at=NOW - RETENTION - timedelta(minutes=1),
    )

    result = await run(sessions, storage, apply=True)

    assert clip.id in result.due_for_retention
    assert clip.id not in result.missing + result.marked
    await db_session.refresh(clip)
    assert clip.state is ClipRecordState.AVAILABLE


async def test_a_clip_just_inside_retention_is_checked(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    clip = await available_clip(
        db_session,
        storage,
        camera,
        stored=None,
        end_at=NOW - RETENTION + timedelta(minutes=1),
    )

    assert clip.id in (await run(sessions, storage)).missing


async def test_a_file_back_by_the_time_it_is_marked_is_left_alone(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Looked at again under the row lock.
    clip = await available_clip(db_session, storage, camera, stored=None)
    real = clip_check._mark

    async def file_back_first(*args: object) -> bool:
        assert clip.location is not None
        await storage.put(
            clip.location, io.BytesIO(DATA), len(DATA), content_type="video/mp4"
        )
        return await real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(clip_check, "_mark", file_back_first)

    result = await run(sessions, storage, apply=True)

    assert clip.id in result.missing
    assert clip.id not in result.marked
    await db_session.refresh(clip)
    assert clip.state is ClipRecordState.AVAILABLE


async def test_a_clip_changed_meanwhile_is_left_alone(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deleted by retention between the look and the mark, say.
    clip = await available_clip(db_session, storage, camera, stored=None)
    real = clip_check._mark

    async def deleted_first(*args: object) -> bool:
        clip.state = ClipRecordState.DELETED
        clip.location = clip.size_bytes = clip.checksum = None
        await db_session.flush()
        return await real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(clip_check, "_mark", deleted_first)

    result = await run(sessions, storage, apply=True)

    assert clip.id not in result.marked
    assert await entries_for(db_session, clip) == []


async def test_a_storage_it_cannot_use_is_an_error(
    sessions: async_sessionmaker[AsyncSession], storage_with_secret: object
) -> None:
    wrong = storage_with_secret("not-the-secret")  # type: ignore[operator]

    with pytest.raises(StorageError):
        await run(sessions, wrong)


# The command


def test_the_report_has_counts_and_ids_never_keys() -> None:
    first, second = uuid.uuid4(), uuid.uuid4()
    result = ClipCheck(
        checked=5,
        missing=[first],
        damaged=[second],
        orphans={"incidents/secret/clips/x-1.mp4"},
    )

    lines = command.report(result, apply=False)

    assert lines == [
        "available clips checked: 5",
        f"missing files: 1: {first}",
        f"damaged files (size or checksum): 1: {second}",
        "missing or damaged but past retention (left to the retention sweep): 0",
        "files no clip points to (not deleted): 1",
        "nothing changed; --apply marks the missing and damaged clips unavailable",
    ]
    assert "secret" not in "\n".join(lines)


def test_the_report_says_what_was_marked() -> None:
    marked = uuid.uuid4()

    lines = command.report(
        ClipCheck(checked=1, missing=[marked], marked=[marked]), apply=True
    )

    assert lines[-1] == f"marked unavailable: 1: {marked}"


def test_many_ids_are_shown_by_count_and_the_first_few() -> None:
    ids = [uuid.UUID(int=n) for n in range(25)]

    line = command.report(ClipCheck(missing=ids), apply=False)[1]

    assert line.startswith("missing files: 25: ")
    assert line.endswith(f"{ids[19]} and 5 more")
    assert str(ids[20]) not in line


@pytest.mark.parametrize(
    ("result", "code"),
    [
        (ClipCheck(checked=3), 0),
        (ClipCheck(missing=[uuid.uuid4()]), 1),
        (ClipCheck(damaged=[uuid.uuid4()]), 1),
        (ClipCheck(due_for_retention=[uuid.uuid4()]), 1),
        (ClipCheck(orphans={"k"}), 1),
    ],
)
def test_the_exit_code_says_whether_anything_was_found(
    result: ClipCheck,
    code: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    applied: list[bool] = []

    async def fake_run(settings: object, *, apply: bool) -> ClipCheck:
        applied.append(apply)
        return result

    monkeypatch.setattr(command, "run", fake_run)

    assert command.main(["--apply"]) == code
    assert applied == [True]
    assert capsys.readouterr().out.startswith("available clips checked:")


def test_a_storage_error_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def down(settings: object, *, apply: bool) -> ClipCheck:
        raise StorageError("clip storage failed: ConnectError")

    monkeypatch.setattr(command, "run", down)

    assert command.main([]) == 2
    assert capsys.readouterr().err == "clip check: clip storage failed: ConnectError\n"


@pytest.mark.parametrize(
    "change",
    [{"db_port": 1}, {"db_password": SecretStr("not-the-password")}],
    ids=["refused", "wrong-login"],
)
def test_a_database_it_cannot_use_exits_2_not_1(
    migrated_db: Settings,
    change: dict[str, object],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1 says "found something"; nothing could be checked.
    broken = migrated_db.model_copy(update=change)
    monkeypatch.setattr(command, "get_settings", lambda: broken)

    assert command.main([]) == 2
    err = capsys.readouterr().err
    assert err.startswith("clip check: the database cannot be used (")
    assert "not-the-password" not in err


async def test_a_wrong_size_is_found_without_reading_the_file(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The listing has the size: no download needed for that.
    clip = await available_clip(db_session, storage, camera, stored=DATA[:-1])
    read: list[str] = []
    real = clip_check.checksum_of

    async def reading(storage: ClipStorage, key: str) -> str | None:
        read.append(key)
        return await real(storage, key)

    monkeypatch.setattr(clip_check, "checksum_of", reading)

    result = await run(sessions, storage)

    assert clip.id in result.damaged
    assert clip.location not in read


async def test_only_available_clips_are_checked(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
) -> None:
    # Already unavailable, file gone: nothing new to report.
    clip = await available_clip(db_session, storage, camera, stored=None)
    clip.state = ClipRecordState.UNAVAILABLE
    await db_session.flush()

    result = await run(sessions, storage, apply=True)

    assert clip.id not in result.missing + result.damaged + result.marked


async def test_a_clip_marked_by_someone_else_meanwhile_is_not_marked_again(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Another run of the check, say: same location, no second audit entry.
    clip = await available_clip(db_session, storage, camera, stored=None)
    real = clip_check._mark

    async def marked_first(*args: object) -> bool:
        clip.state = ClipRecordState.UNAVAILABLE
        await db_session.flush()
        return await real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(clip_check, "_mark", marked_first)

    result = await run(sessions, storage, apply=True)

    assert clip.id not in result.marked
    assert await entries_for(db_session, clip) == []


def test_the_report_offers_apply_for_damaged_clips_too() -> None:
    lines = command.report(ClipCheck(checked=1, damaged=[uuid.uuid4()]), apply=False)

    assert lines[-1].startswith("nothing changed; --apply marks")


def test_the_report_offers_nothing_when_nothing_is_wrong() -> None:
    lines = command.report(ClipCheck(checked=1, orphans={"k"}), apply=False)

    assert lines[-1] == "files no clip points to (not deleted): 1"


@pytest.mark.parametrize(
    ("stored", "then"),
    [(None, DATA), (DATA[:-1], None)],
    ids=["missing-then-back", "damaged-then-gone"],
)
async def test_a_file_changed_before_the_lock_is_left_alone(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    camera: Camera,
    monkeypatch: pytest.MonkeyPatch,
    stored: bytes | None,
    then: bytes | None,
) -> None:
    # Read in full before the row lock, then only looked at under it: a file
    # that came or went in between is for the next run.
    clip = await available_clip(db_session, storage, camera, stored=stored)
    assert clip.location is not None
    key = clip.location
    real = storage.size_of
    calls = 0

    async def changing(name: str) -> int | None:
        nonlocal calls
        calls += 1
        size = await real(name)
        if calls == 1:
            if then is None:
                await storage.delete(key)
            else:
                await storage.put(
                    key, io.BytesIO(then), len(then), content_type="video/mp4"
                )
        return size

    monkeypatch.setattr(storage, "size_of", changing)

    result = await run(sessions, storage, apply=True)

    assert result.marked == []
    assert calls == 2
    await db_session.refresh(clip)
    assert (clip.state, clip.location) == (ClipRecordState.AVAILABLE, key)
    assert await entries_for(db_session, clip) == []
