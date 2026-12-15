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
clip available, and ends the sweep: the storage is down or refusing, so
the next clips would only wait out the same time-out, holding up the
copying. The next sweep tries again. If the database fails after step 1,
the record still says available while the file is gone: playing it shows
it unavailable (api.v1.clips), and the next sweep finishes the job,
deleting a missing file being harmless. A clip that fails with a bug is
left until a restart, so it cannot block the ones after it.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.storage import ClipStorage, StorageError
from app.db.errors import describe, is_database_unavailable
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
    # A full batch was picked: more clips may be due. Not when a file could
    # not be deleted: a storage outage is not retried at once.
    more: bool


async def delete_expired_clips(
    session_factory: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    now: datetime,
    *,
    period: timedelta,
    broken: set[uuid.UUID] | None = None,
) -> ClipSweep:
    """Deletes one batch of clips whose window ended more than `period`
    before `now`, one transaction each. A database outage is raised.

    A clip that fails for another reason (a bug) is added to `broken` and
    left out of later calls given the same set.
    """
    statement = (
        select(Clip.id, Clip.incident_id, Clip.location, Clip.end_at)
        .where(
            Clip.state == ClipRecordState.AVAILABLE,
            Clip.end_at < now - period,
        )
        .order_by(Clip.end_at)
        .limit(BATCH)
    )
    if broken:
        statement = statement.where(Clip.id.not_in(broken))
    async with session_factory() as session:
        rows = (await session.execute(statement)).all()

    deleted = 0
    for clip_id, incident_id, location, end_at in rows:
        if not location:
            # Never: an available clip has one (ck_clips_available_has_file).
            continue
        expired = _Expired(clip_id, incident_id, location, end_at)
        try:
            await storage.delete(expired.location)
            if await _mark_deleted(session_factory, expired, period):
                deleted += 1
        except StorageError as error:
            logger.warning(
                "clip %s: file not deleted, sweep ended, tried again later (%s)",
                clip_id,
                describe(error),
            )
            return ClipSweep(deleted=deleted, more=False)
        except Exception as error:
            if is_database_unavailable(error):
                raise
            if broken is not None:
                broken.add(clip_id)
            logger.error(
                "clip %s not deleted, left until restart (%s)",
                clip_id,
                describe(error),
                exc_info=not isinstance(error, StatementError),
            )
    return ClipSweep(deleted=deleted, more=len(rows) == BATCH)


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
