"""Copying clips from the media server into the clip storage (SRS §13.4).

Run by the archive worker, apart from everything that alarms: a slow or
failed copy never delays an alarm or changes an incident's status (§13.5).

One clip at a time, in three parts, so no transaction stays open while
video is copied:
1. claim: lock the due clip (SKIP LOCKED), count the attempt, and lease it
   for LEASE, in case the worker dies while copying;
2. copy, outside any transaction: is the window fully recorded? then cut it
   out as one MP4 into a temporary file, hashing it, and store it;
3. save the result, if the clip is still ours: the clip, the incident's
   clip_state, an audit entry and incident.updated.

The window [start_at, end_at] is recorded only once end_at has passed, and
MediaMTX writes with a short lag: a new clip is first tried RECORDING_LAG
after end_at, then every RETRY_EVERY until GIVE_UP_AFTER (§13.4 step 4).
"""

import hashlib
import logging
import tempfile
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import BinaryIO

from sqlalchemy import ColumnElement, func, select
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.media import (
    ClipTooLarge,
    MediaServer,
    MediaServerError,
    NoRecording,
    covers,
)
from app.archive.storage import ClipStorage, StorageError
from app.db.errors import describe, is_database_unavailable
from app.db.models import AuditEntry, Camera, Clip, Incident
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import ClipRecordState, ClipState
from app.services.realtime import MessageType, announce

logger = logging.getLogger(__name__)

BATCH = 10
RECORDING_LAG = timedelta(seconds=2)
RETRY_EVERY = timedelta(seconds=5)
# §13.4 step 4 (proposed): 60 s after T + post-roll.
GIVE_UP_AFTER = timedelta(seconds=60)
# Longer than any copy: a clip of a dead worker is tried again after it.
LEASE = timedelta(minutes=2)
# 10 s of 1080p is a few MB; this only stops a runaway download.
MAX_CLIP_BYTES = 200 * 1024 * 1024
CONTENT_TYPE = "video/mp4"
# Who made the change, in the audit entries: no person, this worker.
TRIGGER = "ARCHIVE"


@dataclass(frozen=True)
class Claim:
    clip_id: uuid.UUID
    incident_id: uuid.UUID
    attempt: int
    # The media server's path: the camera code.
    path: str
    start_at: datetime
    end_at: datetime

    @property
    def deadline(self) -> datetime:
        return self.end_at + GIVE_UP_AFTER

    @property
    def key(self) -> str:
        # The storage key: internal, never shown (§13.6). One per attempt,
        # so an outlived attempt's file can be removed without touching the
        # file of the attempt that replaced it.
        return f"incidents/{self.incident_id}/clips/{self.clip_id}-{self.attempt}.mp4"


@dataclass(frozen=True)
class Stored:
    size: int
    checksum: str
    # False: past the deadline with a gap, so only what was recorded
    # (§13.3: a clip continues with the data that is buffered).
    complete: bool


@dataclass(frozen=True)
class Retry:
    reason: str


@dataclass(frozen=True)
class Failed:
    state: ClipRecordState
    code: str


Outcome = Stored | Retry | Failed


async def copy_due_clips(
    session_factory: async_sessionmaker[AsyncSession],
    media: MediaServer,
    storage: ClipStorage,
    now: datetime,
    *,
    broken: set[uuid.UUID] | None = None,
    clock: Callable[[], datetime] | None = None,
) -> int:
    """Tries every clip due at `now` once; returns how many were tried.

    Each clip is claimed, judged and saved at the time `clock` gives then
    (the worker passes the real clock): a batch of slow copies must not
    shorten the later clips' leases. Without a clock, `now` throughout.

    A clip that fails for another reason than a database outage (a bug) is
    added to `broken` and left until a restart, so it cannot block the
    others. An outage is raised: the worker waits and tries again.
    """
    at = clock or (lambda: now)
    statement = (
        select(Clip.id)
        .where(Clip.state == ClipRecordState.PENDING, _due(now))
        .order_by(_due_at())
        .limit(BATCH)
    )
    if broken:
        statement = statement.where(Clip.id.not_in(broken))
    async with session_factory() as session:
        due = (await session.scalars(statement)).all()

    tried = 0
    for clip_id in due:
        try:
            claim = await _claim(session_factory, clip_id, at())
            if claim is None:
                continue
            outcome = await copy_clip(claim, media, storage, at())
            saved = False
            try:
                saved = await _save(session_factory, claim, outcome, at())
            finally:
                if isinstance(outcome, Stored) and not saved:
                    await _drop(storage, claim)
            tried += 1
        except Exception as error:
            if is_database_unavailable(error):
                raise
            if broken is not None:
                broken.add(clip_id)
            logger.error(
                "clip %s failed, left until restart (%s)",
                clip_id,
                describe(error),
                exc_info=not isinstance(error, StatementError),
            )
    return tried


def _due_at() -> ColumnElement[datetime]:
    """When a pending clip is due: its next attempt, or once recorded."""
    return func.coalesce(Clip.next_attempt_at, Clip.end_at + RECORDING_LAG)


def _due(now: datetime) -> ColumnElement[bool]:
    return _due_at() <= now


async def _claim(
    session_factory: async_sessionmaker[AsyncSession],
    clip_id: uuid.UUID,
    now: datetime,
) -> Claim | None:
    async with session_factory() as session:
        # SKIP LOCKED: another archive worker has it.
        row = (
            await session.execute(
                select(Clip, Camera.code)
                .join(Incident, Incident.id == Clip.incident_id)
                .join(Camera, Camera.id == Incident.camera_id)
                .where(
                    Clip.id == clip_id,
                    Clip.state == ClipRecordState.PENDING,
                    _due(now),
                )
                .with_for_update(of=Clip, skip_locked=True)
            )
        ).first()
        if row is None:
            return None
        clip, path = row
        clip.attempts += 1
        clip.next_attempt_at = now + LEASE
        claim = Claim(
            clip_id=clip.id,
            incident_id=clip.incident_id,
            attempt=clip.attempts,
            path=path,
            start_at=clip.start_at,
            end_at=clip.end_at,
        )
        await session.commit()
        return claim


async def copy_clip(
    claim: Claim, media: MediaServer, storage: ClipStorage, now: datetime
) -> Outcome:
    """Copies the window into the storage, or says why not. No database."""
    late = now >= claim.deadline
    try:
        spans = await media.recorded(claim.path, claim.start_at, claim.end_at)
        complete = covers(spans, claim.start_at, claim.end_at)
        if not complete:
            if not late:
                return Retry("not fully recorded yet")
            if not spans:
                # Stream lost, or the camera never sent video (§13.3).
                return Failed(ClipRecordState.UNAVAILABLE, "NO_RECORDING")
        with tempfile.TemporaryFile() as file:
            hashing = _Hashing(file)
            size = await media.download(
                claim.path,
                claim.start_at,
                claim.end_at,
                hashing,
                max_bytes=MAX_CLIP_BYTES,
            )
            file.seek(0)
            await storage.put(claim.key, file, size, content_type=CONTENT_TYPE)
        return Stored(size=size, checksum=hashing.checksum(), complete=complete)
    except ClipTooLarge:
        return Failed(ClipRecordState.ERROR, "CLIP_TOO_LARGE")
    except NoRecording:
        # Gone between the list and the download: the ring buffer moved on.
        if not late:
            return Retry("recording not found")
        return Failed(ClipRecordState.UNAVAILABLE, "NO_RECORDING")
    except MediaServerError as error:
        return _down(late, "MEDIA_SERVER_UNAVAILABLE", error)
    except StorageError as error:
        return _down(late, "CLIP_STORAGE_UNAVAILABLE", error)


def _down(late: bool, code: str, error: Exception) -> Outcome:
    if not late:
        return Retry(f"{code}: {error}")
    return Failed(ClipRecordState.ERROR, code)


class _Hashing:
    """Writes into a file and hashes what passes, in one go."""

    def __init__(self, file: BinaryIO) -> None:
        self._file = file
        self._hash = hashlib.sha256()

    def write(self, data: bytes) -> int:
        self._hash.update(data)
        return self._file.write(data)

    def checksum(self) -> str:
        return f"sha256:{self._hash.hexdigest()}"


async def _save(
    session_factory: async_sessionmaker[AsyncSession],
    claim: Claim,
    outcome: Outcome,
    now: datetime,
) -> bool:
    """Saves the outcome; False if the attempt was outlived (not saved)."""
    async with session_factory() as session:
        clip = await session.scalar(
            select(Clip).where(Clip.id == claim.clip_id).with_for_update()
        )
        if (
            clip is None
            or clip.state is not ClipRecordState.PENDING
            or clip.attempts != claim.attempt
        ):
            # Claimed again after the lease ran out: the newer attempt saves.
            logger.warning("clip %s: attempt %d outlived", claim.clip_id, claim.attempt)
            return False

        if isinstance(outcome, Retry):
            clip.next_attempt_at = now + RETRY_EVERY
            logger.info(
                "clip %s: attempt %d, %s", claim.clip_id, claim.attempt, outcome.reason
            )
            await session.commit()
            return True

        clip.next_attempt_at = None
        if isinstance(outcome, Stored):
            clip.state = ClipRecordState.AVAILABLE
            clip.location = claim.key
            clip.size_bytes = outcome.size
            clip.checksum = outcome.checksum
            clip_state = ClipState.AVAILABLE
            session.add(
                _entry(
                    claim,
                    "clip.archived",
                    AuditResult.SUCCESS,
                    reason=None,
                    size_bytes=outcome.size,
                    complete=outcome.complete,
                )
            )
        else:
            clip.state = outcome.state
            clip.error_code = (
                outcome.code if outcome.state is ClipRecordState.ERROR else None
            )
            clip_state = ClipState.UNAVAILABLE
            session.add(
                _entry(claim, "clip.failed", AuditResult.FAILED, reason=outcome.code)
            )
            # BE-FR-51: logged, and the incident stays as it is.
            logger.warning(
                "clip %s of incident %s %s: %s",
                claim.clip_id,
                claim.incident_id,
                outcome.state.value,
                outcome.code,
            )

        incident = await session.scalar(
            select(Incident).where(Incident.id == claim.incident_id).with_for_update()
        )
        if incident is None:
            raise RuntimeError(f"clip {claim.clip_id} has no incident")
        # The card's summary only; the status is never touched (§13.5).
        incident.clip_state = clip_state
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
        return True


async def _drop(storage: ClipStorage, claim: Claim) -> None:
    """Removes a stored file no record points to (an outlived or unsaved
    attempt): video of people is not kept untracked. Never raises."""
    try:
        await storage.delete(claim.key)
    except Exception as error:
        logger.error(
            "clip %s: file of attempt %d not removed (%s)",
            claim.clip_id,
            claim.attempt,
            describe(error),
        )


def _entry(
    claim: Claim,
    action: str,
    result: AuditResult,
    *,
    reason: str | None,
    **context: object,
) -> AuditEntry:
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action=action,
        object_type=AuditObjectType.CLIP,
        object_id=str(claim.clip_id),
        result=result,
        reason=reason,
        access_context={
            "trigger": TRIGGER,
            "incident_id": str(claim.incident_id),
            "attempt": claim.attempt,
            **context,
        },
    )
