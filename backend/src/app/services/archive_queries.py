"""Searching the clip archive (SRS §8.6, §13.7, BE-FR-52).

One card per clip record, whatever its state: a failed clip is listed too
(BE-FR-51), so the archive never hides an incident. Newest first by the
incident's time, then by clip id, paged by cursor as the feed is.

Each search is audited (§10 row 11, "Logged"): what was asked for and how
many cards came back, not the clips themselves, since none is played here.
"""

import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Select, and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Camera, Clip, Incident
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.incident import ClipRecordState, IncidentStatus, IncidentType
from app.services.changes import Actor
from app.services.incident_queries import CameraRef
from app.services.paging import InvalidCursor


@dataclass(frozen=True)
class ArchiveFilters:
    """All optional; given ones must all match (BE-FR-52, §13.7)."""

    statuses: frozenset[IncidentStatus] | None = None
    incident_types: frozenset[IncidentType] | None = None
    clip_states: frozenset[ClipRecordState] | None = None
    camera_id: uuid.UUID | None = None
    # The incident's occurred_at in [occurred_from, occurred_to), as in the
    # feed: day after day never lists a clip twice.
    occurred_from: datetime | None = None
    occurred_to: datetime | None = None

    def audited(self) -> dict[str, Any]:
        """The filters as stored in the audit entry; unset ones left out."""

        def names(values: frozenset[Any] | None) -> list[str] | None:
            return sorted(value.value for value in values) if values else None

        return {
            "status": names(self.statuses),
            "incident_type": names(self.incident_types),
            "clip_state": names(self.clip_states),
            "camera_id": str(self.camera_id) if self.camera_id else None,
            "from": self.occurred_from.isoformat() if self.occurred_from else None,
            "to": self.occurred_to.isoformat() if self.occurred_to else None,
        }


@dataclass(frozen=True)
class ArchiveRow:
    clip: Clip
    incident: Incident
    camera: CameraRef


@dataclass(frozen=True)
class ArchivePage:
    rows: list[ArchiveRow]
    # None: there is no further page.
    next_cursor: str | None


async def search(
    session: AsyncSession,
    filters: ArchiveFilters,
    *,
    actor: Actor,
    limit: int,
    cursor: str | None = None,
) -> ArchivePage:
    """One page of clip cards; audited. InvalidCursor for a cursor not ours
    (nothing is audited then: nothing was searched)."""
    statement = _filtered(filters)
    if cursor is not None:
        statement = statement.where(_after(_decode(cursor)))
    found = (
        await session.execute(
            statement.order_by(Incident.occurred_at.desc(), Clip.id.desc()).limit(
                limit + 1
            )
        )
    ).all()
    rows = [
        ArchiveRow(
            clip=clip,
            incident=incident,
            camera=CameraRef(id=id_, code=code, name=name),
        )
        for clip, incident, id_, code, name in found
    ]
    next_cursor = None
    if len(rows) > limit:
        rows = rows[:limit]
        next_cursor = _encode(rows[-1])
    # About many clips (or none): no object id.
    session.add(
        AuditEntry(
            actor_id=actor.id,
            actor_role=actor.role,
            action="archive.search",
            object_type=AuditObjectType.CLIP,
            object_id=None,
            result=AuditResult.SUCCESS,
            access_context=audit_context(
                actor.request_id,
                **filters.audited(),
                # Only when set: a first page says nothing about it.
                next_page=True if cursor is not None else None,
                results=len(rows),
            ),
        )
    )
    await session.flush()
    return ArchivePage(rows=rows, next_cursor=next_cursor)


def _filtered(
    filters: ArchiveFilters,
) -> Select[Clip, Incident, uuid.UUID, str, str]:
    statement = (
        select(Clip, Incident, Camera.id, Camera.code, Camera.name)
        .join(Incident, Incident.id == Clip.incident_id)
        .join(Camera, Camera.id == Incident.camera_id)
    )
    if filters.statuses is not None:
        statement = statement.where(Incident.status.in_(filters.statuses))
    if filters.incident_types is not None:
        statement = statement.where(Incident.incident_type.in_(filters.incident_types))
    if filters.clip_states is not None:
        statement = statement.where(Clip.state.in_(filters.clip_states))
    if filters.camera_id is not None:
        statement = statement.where(Incident.camera_id == filters.camera_id)
    if filters.occurred_from is not None:
        statement = statement.where(Incident.occurred_at >= filters.occurred_from)
    if filters.occurred_to is not None:
        statement = statement.where(Incident.occurred_at < filters.occurred_to)
    return statement


@dataclass(frozen=True)
class _Position:
    """Where a page ended: the sort key of its last card."""

    occurred_at: datetime
    clip_id: uuid.UUID


def _after(position: _Position) -> Any:
    # After, newest first: older; or as old and a smaller clip id.
    return or_(
        Incident.occurred_at < position.occurred_at,
        and_(
            Incident.occurred_at == position.occurred_at,
            Clip.id < position.clip_id,
        ),
    )


def _encode(row: ArchiveRow) -> str:
    position = {
        "occurred_at": row.incident.occurred_at.isoformat(),
        "clip_id": str(row.clip.id),
    }
    return base64.urlsafe_b64encode(json.dumps(position).encode()).decode()


def _decode(cursor: str) -> _Position:
    # Untrusted: anything that is not exactly what _encode makes is refused.
    try:
        loaded = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    except (ValueError, binascii.Error) as error:
        raise InvalidCursor("cursor is not valid") from error
    if not isinstance(loaded, dict):
        raise InvalidCursor("cursor is not valid")
    occurred, clip_id = loaded.get("occurred_at"), loaded.get("clip_id")
    if not isinstance(occurred, str) or not isinstance(clip_id, str):
        raise InvalidCursor("cursor is not valid")
    try:
        position = _Position(
            occurred_at=datetime.fromisoformat(occurred), clip_id=uuid.UUID(clip_id)
        )
    except ValueError as error:
        raise InvalidCursor("cursor is not valid") from error
    if position.occurred_at.utcoffset() is None:
        raise InvalidCursor("cursor is not valid")
    return position
