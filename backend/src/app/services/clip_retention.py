"""Deleting clips past their retention period (SRS §13.10, OQ-17).

Run by the archive worker, which holds the clip storage. The deletion
procedure, for each available clip whose window ended more than the
period ago (false alarms too):
1. delete its file from the clip storage, outside any transaction;
2. mark the record deleted, if it still is the clip that was picked: no
   location, size or checksum; the incident's clip_state deleted; a
   clip.deleted audit entry and incident.updated.

File first: a record is never marked deleted while its file is still
there. The record stays, so the archive and the audit still show that the
clip existed, and when it went. A file that cannot be deleted keeps its
clip available; the next sweep tries again. If the database fails after
step 1, the record still says available while the file is gone: playing
it shows it unavailable (api.v1.clips), and the next sweep finishes the
job, deleting a missing file being harmless.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.storage import ClipStorage, StorageError
from app.db.errors import describe
from app.db.models import AuditEntry, Clip, Incident
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import ClipRecordState, ClipState
from app.services.realtime import MessageType, announce

logger = logging.getLogger(__name__)

BATCH = 100
CLIP_DELETED = "clip.deleted"
# Who made the change, in the audit entries: no person, the archive worker.
TRIGGER = "ARCHIVE"


@dataclass(frozen=True)
class _Expired:
    clip_id: uuid.UUID
    incident_id: uuid.UUID
    location: str
    end_at: datetime


@dataclass(frozen=True)
class ClipSweep:
    deleted: int
    # A full batch was deleted: more clips may be due. Not when some files
    # could not be deleted: a storage outage must not be retried every tick.
    more: bool


async def delete_expired_clips(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    now: datetime,
    *,
    period: timedelta,
) -> ClipSweep:
    """Deletes one batch of clips whose window ended more than `period`
    before `now`, one transaction each. A database outage is raised."""
    async with session_factory() as session:
        rows = (
            await session.execute(
                select(Clip.id, Clip.incident_id, Clip.location, Clip.end_at)
                .where(
                    Clip.state == ClipRecordState.AVAILABLE,
                    Clip.end_at < now - period,
                )
                .order_by(Clip.end_at)
                .limit(BATCH)
            )
        ).all()

    deleted = 0
    for clip_id, incident_id, location, end_at in rows:
        if not location:
            # Never: an available clip has one (ck_clips_available_has_file).
            continue
        expired = _Expired(clip_id, incident_id, location, end_at)
        try:
            await storage.delete(expired.location)
        except StorageError as error:
            logger.warning(
                "clip %s: file not deleted, tried again later (%s)",
                clip_id,
                describe(error),
            )
            continue
        if await _mark_deleted(session_factory, expired, period):
            deleted += 1
    return ClipSweep(deleted=deleted, more=deleted == BATCH)


async def _mark_deleted(
    session_factory: async_sessionmaker[AsyncSession],
    expired: _Expired,
    period: timedelta,
) -> bool:
    async with session_factory() as session:
        clip = await session.scalar(
            select(Clip).where(Clip.id == expired.clip_id).with_for_update()
        )
        if (
            clip is None
            or clip.state is not ClipRecordState.AVAILABLE
            or clip.location != expired.location
        ):
            # Another worker marked it first.
            return False
        clip.state = ClipRecordState.DELETED
        clip.location = None
        clip.size_bytes = None
        clip.checksum = None
        # Clip first, then incident: the order the archive copy locks them.
        incident = await session.scalar(
            select(Incident).where(Incident.id == clip.incident_id).with_for_update()
        )
        if incident is None:
            raise RuntimeError(f"clip {clip.id} has no incident")
        incident.clip_state = ClipState.DELETED
        session.add(
            AuditEntry(
                actor_id=None,
                actor_role=None,
                action=CLIP_DELETED,
                object_type=AuditObjectType.CLIP,
                object_id=str(clip.id),
                result=AuditResult.SUCCESS,
                reason="retention",
                access_context={
                    "trigger": TRIGGER,
                    "incident_id": str(clip.incident_id),
                    "end_at": expired.end_at.isoformat(),
                    "retention_days": period.days,
                },
            )
        )
        await announce(session, MessageType.INCIDENT_UPDATED, incident)
        await session.commit()
    logger.info("clip %s of incident %s deleted", expired.clip_id, expired.incident_id)
    return True
