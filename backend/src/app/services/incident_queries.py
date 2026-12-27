"""Reading incidents for the API: feed, card, history, escalations (§8.4).

By default the feed is sorted by severity (Critical first, BE-FR-20), then
newest first, then by id, so two incidents at the same moment still have a
fixed order. FeedSort.NEWEST leaves the severity out, for a journal read
in time order: with many critical incidents, the others would otherwise
never reach the first page. "Newest"
is the time BE received the event, not the ML clock's occurred_at: BE's
clock is the authority (SRS §6.1), and a late or skewed event must not push
a fresh alarm off the first page. Pages use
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
from enum import StrEnum
from typing import Any

from sqlalchemy import Select, and_, case, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AuditEntry,
    Camera,
    Clip,
    Escalation,
    Identification,
    Incident,
    Participant,
    Timer,
    Zone,
)
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.identification import IdentificationStatus
from app.domain.incident import (
    SEVERITY_RANK,
    IncidentStatus,
    IncidentType,
    Role,
    TimerState,
)
from app.services.paging import InvalidCursor


class FeedSort(StrEnum):
    SEVERITY = "severity"  # Critical first, then newest (BE-FR-20)
    NEWEST = "newest"  # newest first, whatever the severity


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
class CameraRef:
    """The camera columns the API shows; never the source address (it can
    hold a password, §8.3) or settings, which are then not even loaded."""

    id: uuid.UUID
    code: str
    name: str


_CAMERA_COLUMNS = (Camera.id, Camera.code, Camera.name)


@dataclass(frozen=True)
class FeedRow:
    incident: Incident
    camera: CameraRef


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
    sort: FeedSort = FeedSort.SEVERITY,
) -> FeedResult:
    """One page of the feed. Raises InvalidCursor for a cursor not ours,
    or one made for the other order."""
    statement = _filtered(filters)
    if cursor is not None:
        statement = statement.where(_after(_decode(cursor, sort), sort))
    by_rank = [_RANK] if sort is FeedSort.SEVERITY else []
    # One more than asked for: if it exists, there is a next page.
    found = (
        await session.execute(
            statement.order_by(
                *by_rank, Incident.created_received_at.desc(), Incident.id.desc()
            ).limit(limit + 1)
        )
    ).all()
    rows = [
        FeedRow(incident=incident, camera=CameraRef(id=id_, code=code, name=name))
        for incident, id_, code, name in found
    ]
    if len(rows) <= limit:
        return FeedResult(rows=rows, next_cursor=None)
    rows = rows[:limit]
    return FeedResult(rows=rows, next_cursor=_encode(rows[-1].incident, sort))


def _filtered(filters: FeedFilters) -> Select[Incident, uuid.UUID, str, str]:
    statement = select(Incident, *_CAMERA_COLUMNS).join(
        Camera, Camera.id == Incident.camera_id
    )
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
    received_at: datetime
    id: uuid.UUID


def _after(position: _Position, sort: FeedSort) -> Any:
    # "After" in the feed order: a higher rank (less severe); or the same
    # rank and older; or the same rank and moment and a smaller id. Spelled
    # out, because the order mixes ascending and descending. Newest first
    # is the same without the rank.
    received = Incident.created_received_at
    if sort is FeedSort.NEWEST:
        return or_(
            received < position.received_at,
            and_(received == position.received_at, Incident.id < position.id),
        )
    return or_(
        _RANK > position.rank,
        and_(_RANK == position.rank, received < position.received_at),
        and_(
            _RANK == position.rank,
            received == position.received_at,
            Incident.id < position.id,
        ),
    )


def _encode(incident: Incident, sort: FeedSort) -> str:
    position = {
        "sort": sort.value,
        "rank": SEVERITY_RANK[incident.severity],
        "received_at": incident.created_received_at.isoformat(),
        "id": str(incident.id),
    }
    return base64.urlsafe_b64encode(json.dumps(position).encode()).decode()


def _decode(cursor: str, sort: FeedSort) -> _Position:
    # The cursor comes back from the client, so it is untrusted: anything
    # that is not exactly what _encode makes is refused, not guessed at.
    try:
        loaded = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    except (ValueError, binascii.Error) as error:
        raise InvalidCursor("cursor is not valid") from error
    # Types first: e.g. uuid.UUID(123) fails with AttributeError, not
    # ValueError, so checking the type up front is simpler than catching
    # every way a wrong type can fail.
    if not isinstance(loaded, dict):
        raise InvalidCursor("cursor is not valid")
    # A place in one order means nothing in the other: going on from it
    # would skip incidents. Cursors made before there was a choice have no
    # "sort" and belong to the severity order.
    if loaded.get("sort", FeedSort.SEVERITY.value) != sort.value:
        raise InvalidCursor("cursor is for another order")
    rank, received, id_ = (
        loaded.get("rank"),
        loaded.get("received_at"),
        loaded.get("id"),
    )
    if (
        not isinstance(rank, int)
        or isinstance(rank, bool)
        or rank not in SEVERITY_RANK.values()
        or not isinstance(received, str)
        or not isinstance(id_, str)
    ):
        raise InvalidCursor("cursor is not valid")
    try:
        received_at = datetime.fromisoformat(received)
        position = _Position(rank=rank, received_at=received_at, id=uuid.UUID(id_))
    except ValueError as error:
        raise InvalidCursor("cursor is not valid") from error
    if received_at.utcoffset() is None:
        raise InvalidCursor("cursor is not valid")
    return position


@dataclass(frozen=True)
class CardData:
    """Everything the card shows about one incident (BE-FR-21)."""

    incident: Incident
    camera: CameraRef
    zone: Zone | None
    participants: list[Participant]
    # Only the timers still running: a fired or cancelled one is history.
    pending_timers: list[Timer]
    clip: Clip | None
    # participant id -> state, for participants with a face from ML.
    identification_statuses: dict[uuid.UUID, IdentificationStatus]


async def card(session: AsyncSession, incident_id: uuid.UUID) -> CardData | None:
    """The card of this incident, or None if there is no such incident."""
    found = (
        await session.execute(
            select(Incident, *_CAMERA_COLUMNS)
            .join(Camera, Camera.id == Incident.camera_id)
            .where(Incident.id == incident_id)
        )
    ).first()
    if found is None:
        return None
    incident, camera_id, code, name = found
    camera = CameraRef(id=camera_id, code=code, name=name)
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
    # The state only, never a result: reading one is audited (BE-FR-47).
    statuses = await session.execute(
        select(Identification.participant_id, Identification.status).where(
            Identification.incident_id == incident_id
        )
    )
    return CardData(
        incident=incident,
        camera=camera,
        zone=zone,
        participants=list(participants),
        pending_timers=list(timers),
        clip=clip,
        identification_statuses={row[0]: row[1] for row in statuses.all()},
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
            # Only what happened: a refused attempt is audited too (BE-FR-18),
            # but changed nothing.
            AuditEntry.result == AuditResult.SUCCESS,
        )
        # id, not time: two changes in one transaction share occurred_at
        # (T1 and T3 of an unannounced fight), the id keeps their order.
        .order_by(AuditEntry.id)
    )
    changes: list[StatusChange] = []
    for entry in entries:
        to_status = _status(entry.access_context.get("to_status"))
        # An entry without a readable target status is left out rather than
        # making the whole history fail.
        if to_status is None:
            continue
        changes.append(
            StatusChange(
                at=entry.occurred_at,
                from_status=_status(entry.access_context.get("from_status")),
                to_status=to_status,
                actor_role=entry.actor_role,
            )
        )
    return changes


def _status(value: object) -> IncidentStatus | None:
    if not isinstance(value, str):
        return None
    try:
        return IncidentStatus(value)
    except ValueError:
        return None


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
