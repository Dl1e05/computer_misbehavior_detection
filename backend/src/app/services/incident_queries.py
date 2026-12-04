"""Reading incidents for the API: feed, card, history, escalations (§8.4).

The feed is sorted by severity (Critical first), then newest first, then by
id, so two incidents at the same moment still have a fixed order. Pages use
a cursor (keyset pagination): "everything after this incident in this
order", never "skip the first N". With "skip N", an alarm arriving while
someone scrolls would push one incident onto the next page twice.
"""

import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import Select, and_, case, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AuditEntry,
    Camera,
    Clip,
    Escalation,
    Incident,
    Participant,
    Timer,
    Zone,
)
from app.domain.audit import AuditObjectType
from app.domain.incident import (
    SEVERITY_RANK,
    IncidentStatus,
    IncidentType,
    Role,
    TimerState,
)


class InvalidCursor(ValueError):
    """The cursor was not made by this API (or was changed)."""


@dataclass(frozen=True)
class FeedFilters:
    """All optional; given ones must all match (SRS §8.4)."""

    statuses: frozenset[IncidentStatus] | None = None
    incident_types: frozenset[IncidentType] | None = None
    camera_id: uuid.UUID | None = None
    # occurred_at in [occurred_from, occurred_to): the end is not included,
    # so day after day never counts an incident twice.
    occurred_from: datetime | None = None
    occurred_to: datetime | None = None


@dataclass(frozen=True)
class FeedRow:
    incident: Incident
    camera: Camera


@dataclass(frozen=True)
class FeedResult:
    rows: list[FeedRow]
    # None: there is no further page.
    next_cursor: str | None


# Severity as a number, Critical lowest: from the domain's one order.
_RANK = case(
    *(
        (Incident.severity == severity, rank)
        for severity, rank in SEVERITY_RANK.items()
    ),
    else_=len(SEVERITY_RANK),
)


async def feed(
    session: AsyncSession,
    filters: FeedFilters,
    *,
    limit: int,
    cursor: str | None = None,
) -> FeedResult:
    """One page of the feed. Raises InvalidCursor for a cursor not ours."""
    statement = _filtered(filters)
    if cursor is not None:
        statement = statement.where(_after(_decode(cursor)))
    # One more than asked for: if it exists, there is a next page.
    found = (
        await session.execute(
            statement.order_by(
                _RANK, Incident.occurred_at.desc(), Incident.id.desc()
            ).limit(limit + 1)
        )
    ).all()
    rows = [FeedRow(incident=incident, camera=camera) for incident, camera in found]
    if len(rows) <= limit:
        return FeedResult(rows=rows, next_cursor=None)
    rows = rows[:limit]
    return FeedResult(rows=rows, next_cursor=_encode(rows[-1].incident))


def _filtered(filters: FeedFilters) -> Select[Incident, Camera]:
    statement = select(Incident, Camera).join(Camera, Camera.id == Incident.camera_id)
    if filters.statuses is not None:
        statement = statement.where(Incident.status.in_(filters.statuses))
    if filters.incident_types is not None:
        statement = statement.where(Incident.incident_type.in_(filters.incident_types))
    if filters.camera_id is not None:
        statement = statement.where(Incident.camera_id == filters.camera_id)
    if filters.occurred_from is not None:
        statement = statement.where(Incident.occurred_at >= filters.occurred_from)
    if filters.occurred_to is not None:
        statement = statement.where(Incident.occurred_at < filters.occurred_to)
    return statement


@dataclass(frozen=True)
class _Position:
    """Where a page ended: the sort key of its last incident."""

    rank: int
    occurred_at: datetime
    id: uuid.UUID


def _after(position: _Position) -> Any:
    # "After" in the feed order: a higher rank (less severe); or the same
    # rank and older; or the same rank and moment and a smaller id. Spelled
    # out, because the order mixes ascending and descending.
    return or_(
        _RANK > position.rank,
        and_(_RANK == position.rank, Incident.occurred_at < position.occurred_at),
        and_(
            _RANK == position.rank,
            Incident.occurred_at == position.occurred_at,
            Incident.id < position.id,
        ),
    )


def _encode(incident: Incident) -> str:
    position = {
        "rank": SEVERITY_RANK[incident.severity],
        "occurred_at": incident.occurred_at.isoformat(),
        "id": str(incident.id),
    }
    return base64.urlsafe_b64encode(json.dumps(position).encode()).decode()


def _decode(cursor: str) -> _Position:
    # The cursor comes back from the client, so it is untrusted: anything
    # that is not exactly what _encode makes is refused, not guessed at.
    try:
        loaded = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        rank = loaded["rank"]
        occurred_at = datetime.fromisoformat(loaded["occurred_at"])
        position = _Position(
            rank=rank, occurred_at=occurred_at, id=uuid.UUID(loaded["id"])
        )
    except (ValueError, TypeError, KeyError, binascii.Error) as error:
        raise InvalidCursor("cursor is not valid") from error
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or rank not in SEVERITY_RANK.values()
        or occurred_at.utcoffset() is None
    ):
        raise InvalidCursor("cursor is not valid")
    return position


@dataclass(frozen=True)
class CardData:
    """Everything the card shows about one incident (BE-FR-21)."""

    incident: Incident
    camera: Camera
    zone: Zone | None
    participants: list[Participant]
    # Only the timers still running: a fired or cancelled one is history.
    pending_timers: list[Timer]
    clip: Clip | None


async def card(session: AsyncSession, incident_id: uuid.UUID) -> CardData | None:
    """The card of this incident, or None if there is no such incident."""
    found = (
        await session.execute(
            select(Incident, Camera)
            .join(Camera, Camera.id == Incident.camera_id)
            .where(Incident.id == incident_id)
        )
    ).first()
    if found is None:
        return None
    incident, camera = found
    zone = (
        await session.get(Zone, incident.zone_id)
        if incident.zone_id is not None
        else None
    )
    participants = await session.scalars(
        select(Participant)
        .where(Participant.incident_id == incident_id)
        # Stable order for the UI: by run, then by track.
        .order_by(Participant.run_id, Participant.track_id)
    )
    timers = await session.scalars(
        select(Timer)
        .where(Timer.incident_id == incident_id, Timer.state == TimerState.PENDING)
        .order_by(Timer.deadline_at)
    )
    # At most one: clips.incident_id is unique (BE-FR-48).
    clip = await session.scalar(select(Clip).where(Clip.incident_id == incident_id))
    return CardData(
        incident=incident,
        camera=camera,
        zone=zone,
        participants=list(participants),
        pending_timers=list(timers),
        clip=clip,
    )


async def exists(session: AsyncSession, incident_id: uuid.UUID) -> bool:
    found = await session.scalar(select(Incident.id).where(Incident.id == incident_id))
    return found is not None


@dataclass(frozen=True)
class StatusChange:
    at: datetime
    from_status: IncidentStatus | None
    to_status: IncidentStatus
    actor_role: Role | None


# The audit actions that record a status of an incident (creation is from
# none). Escalations and views are not status changes.
_STATUS_ACTIONS = ("incident.created", "incident.transition")


async def history(session: AsyncSession, incident_id: uuid.UUID) -> list[StatusChange]:
    """Status changes, oldest first, read from the audit log.

    The audit is written in the same transaction as each change (BE-FR-14),
    so it is the record of what happened, not a copy that could drift.
    """
    entries = await session.scalars(
        select(AuditEntry)
        .where(
            AuditEntry.object_type == AuditObjectType.INCIDENT,
            AuditEntry.object_id == str(incident_id),
            AuditEntry.action.in_(_STATUS_ACTIONS),
        )
        # id, not time: two changes in one transaction share occurred_at
        # (T1 and T3 of an unannounced fight), the id keeps their order.
        .order_by(AuditEntry.id)
    )
    return [
        StatusChange(
            at=entry.occurred_at,
            from_status=_status(entry.access_context.get("from_status")),
            to_status=IncidentStatus(entry.access_context["to_status"]),
            actor_role=entry.actor_role,
        )
        for entry in entries
    ]


def _status(value: object) -> IncidentStatus | None:
    return IncidentStatus(value) if isinstance(value, str) else None


async def escalations(
    session: AsyncSession, incident_id: uuid.UUID
) -> list[Escalation]:
    return list(
        await session.scalars(
            select(Escalation)
            .where(Escalation.incident_id == incident_id)
            .order_by(Escalation.level)
        )
    )
