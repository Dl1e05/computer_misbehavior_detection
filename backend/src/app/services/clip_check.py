"""Checks the clip storage against the Clip table (SRS §18.5).

"Clip storage is checked separately" from the database backup: every
available clip's file must be in the storage, of the recorded size, with
the recorded checksum (sha256, read in full). Found:

- missing: no file under the clip's location;
- damaged: a file of another size or checksum;
- orphans: files no clip points to (any state), e.g. left by a copy whose
  record was then not saved. Only counted, never deleted: one may be a copy
  being saved this very moment.

With apply, a missing or damaged clip is marked unavailable, "reported as
unavailable with reason, not silently removed": the record stays, as an
unavailable clip always is, without a file (a damaged one is deleted, file
first as the retention sweep does: the sweep only takes available clips,
and a retry saves a new file, so a kept one would stay for good); a
clip.unavailable audit entry gives the reason (CLIP_OBJECT_MISSING or
CLIP_OBJECT_DAMAGED), the incident's clip_state becomes unavailable and is
announced. Each file is looked at again first, then the clip under its row
lock: still available, same location, the file still there or still not
(the full read stays outside the lock). A clip past its retention period
is left to the retention sweep, which may have deleted the file and not
yet the record (clip_retention, file first).

Results name clips by ID only, never by storage key (§13.6).
"""

import hashlib
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.storage import ClipStorage, NoSuchObject
from app.db.models import AuditEntry, Clip, Incident
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import ClipRecordState, ClipState
from app.services.realtime import MessageType, announce

logger = logging.getLogger(__name__)

CLIP_UNAVAILABLE = "clip.unavailable"
# Who made the change, in the audit entries: no person, this check.
TRIGGER = "CLIP_CHECK"


class Problem(StrEnum):
    MISSING = "CLIP_OBJECT_MISSING"
    DAMAGED = "CLIP_OBJECT_DAMAGED"


@dataclass
class ClipCheck:
    checked: int = 0
    missing: list[uuid.UUID] = field(default_factory=list)
    damaged: list[uuid.UUID] = field(default_factory=list)
    # Missing or damaged, but past the retention period: the sweep's.
    due_for_retention: list[uuid.UUID] = field(default_factory=list)
    marked: list[uuid.UUID] = field(default_factory=list)
    # Keys: kept here for the caller's own use, never printed.
    orphans: set[str] = field(default_factory=set, repr=False)

    @property
    def found_anything(self) -> bool:
        return bool(
            self.missing or self.damaged or self.due_for_retention or self.orphans
        )


@dataclass(frozen=True)
class _Available:
    clip_id: uuid.UUID
    location: str
    size_bytes: int | None
    checksum: str | None
    end_at: datetime


async def checksum_of(storage: ClipStorage, key: str) -> str | None:
    """The stored file's checksum, as the archive records it; None if gone."""
    digest = hashlib.sha256()
    try:
        stream = await storage.open(key)
    except NoSuchObject:
        return None
    async for chunk in stream.chunks():
        digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


async def _problem(
    storage: ClipStorage, clip: _Available, size: int | None
) -> Problem | None:
    if size is None:
        return Problem.MISSING
    if clip.size_bytes is not None and size != clip.size_bytes:
        return Problem.DAMAGED
    if clip.checksum:
        found = await checksum_of(storage, clip.location)
        if found is None:
            return Problem.MISSING
        if found != clip.checksum:
            return Problem.DAMAGED
    return None


async def check_clips(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    now: datetime,
    *,
    retention: timedelta,
    apply: bool = False,
) -> ClipCheck:
    """Compares the storage with the available clips; with apply, marks
    the missing and damaged ones unavailable. Raises StorageError if the
    storage cannot be listed or read."""
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(
                    Clip.id, Clip.location, Clip.size_bytes, Clip.checksum, Clip.end_at
                )
                .where(Clip.state == ClipRecordState.AVAILABLE)
                .order_by(Clip.end_at)
            )
        ).all()
        pointed = set(
            (
                await session.scalars(
                    select(Clip.location).where(Clip.location.is_not(None))
                )
            ).all()
        )
    # Listed after the records: a file copied meanwhile is an orphan for
    # now, never a clip seen missing.
    stored = await storage.list_sizes()
    result = ClipCheck(orphans=set(stored) - pointed)
    for clip_id, location, size_bytes, checksum, end_at in rows:
        if not location:
            # Never: an available clip has one (ck_clips_available_has_file).
            continue
        clip = _Available(clip_id, location, size_bytes, checksum, end_at)
        result.checked += 1
        problem = await _problem(storage, clip, stored.get(location))
        if problem is None:
            continue
        if end_at < now - retention:
            result.due_for_retention.append(clip_id)
            continue
        (result.missing if problem is Problem.MISSING else result.damaged).append(
            clip_id
        )
        if apply and await _mark(session_factory, storage, clip):
            result.marked.append(clip_id)
    return result


async def _mark(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    seen: _Available,
) -> bool:
    # Read again in full before the lock: a file back meanwhile is no problem.
    problem = await _problem(storage, seen, await storage.size_of(seen.location))
    if problem is None:
        return False
    async with session_factory() as session:
        clip = await session.scalar(
            select(Clip).where(Clip.id == seen.clip_id).with_for_update()
        )
        if (
            clip is None
            or clip.state is not ClipRecordState.AVAILABLE
            or clip.location != seen.location
        ):
            # Changed meanwhile (deleted by retention, say): not ours.
            return False
        # Under the lock, only whether the file is there: no one writes to a
        # saved clip's location, so its content cannot have changed.
        if (await storage.size_of(seen.location) is None) is not (
            problem is Problem.MISSING
        ):
            return False
        if problem is Problem.DAMAGED:
            await storage.delete(seen.location)
        clip.state = ClipRecordState.UNAVAILABLE
        clip.location = None
        clip.size_bytes = None
        clip.checksum = None
        # Clip first, then incident: the order the archive copy locks them.
        incident = await session.scalar(
            select(Incident).where(Incident.id == clip.incident_id).with_for_update()
        )
        if incident is None:
            raise RuntimeError(f"clip {clip.id} has no incident")
        incident.clip_state = ClipState.UNAVAILABLE
        session.add(
            AuditEntry(
                actor_id=None,
                actor_role=None,
                action=CLIP_UNAVAILABLE,
                object_type=AuditObjectType.CLIP,
                object_id=str(clip.id),
                result=AuditResult.FAILED,
                reason=problem.value,
                access_context={
                    "trigger": TRIGGER,
                    "incident_id": str(clip.incident_id),
                },
            )
        )
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
    logger.warning(
        "clip %s of incident %s marked unavailable: %s",
        seen.clip_id,
        clip.incident_id,
        problem.value,
    )
    return True
