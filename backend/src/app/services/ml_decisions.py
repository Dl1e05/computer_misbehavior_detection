"""Operators' decisions for the ML node's feedback (SRS §8.3, §20 "New").

The ML node keeps every alarm it sent and learns from what people decided
about it. It asks by its own event_id, so each decision is listed once per
event that went into the incident: the first event and every repeat.

Only human decisions: CONFIRMED and FALSE_ALARM, and CLOSED (which only
follows CONFIRMED). NOT_CONFIRMED is the suspicion timer, not a person, and
open statuses are not decided yet.

`since` is on the decision time, not on when the incident happened. A
person decides after the alarm reached BE, so a decision on any alarm ML
still waits for is later than ML's `since` (its oldest open alarm, minus a
margin), however far apart the incident's events are: a fight's
confirmation may come long after the suspicion that started the incident,
for example when ML's outbox replays it after an outage. Only a clock skew
larger than ML's margin (60 s) would hide one; BE warns at 2 s.

The list is in decision order. An incident that moves on (CONFIRMED, then
CLOSED) only moves later, so paging never skips it, and a new decision is
always at the end: a node may carry on from a cursor on its next poll.

event_id → incident comes from processed_events, so an event is listed for
as long as that row is kept (RETENTION_PROCESSED_EVENTS_DAYS). After that its
decision is no longer offered; ML leaves such an alarm without a label.
"""

import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import String, case, cast, select, tuple_
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Incident, ProcessedEvent
from app.domain.incident import IncidentStatus
from app.services.paging import InvalidCursor

DECIDED = (
    IncidentStatus.CONFIRMED,
    IncidentStatus.FALSE_ALARM,
    IncidentStatus.CLOSED,
)


@dataclass(frozen=True)
class Decision:
    event_id: uuid.UUID
    incident_id: uuid.UUID
    status: IncidentStatus
    # When the incident reached this status (the status actions set it).
    decided_at: datetime
    occurred_at: datetime


@dataclass(frozen=True)
class DecisionPage:
    items: list[Decision]
    next_cursor: str | None


# Where a page ended: the decision time, the incident id and the event id,
# which is the order of the list.
_Position = tuple[datetime, uuid.UUID, uuid.UUID]


async def decisions(
    session: AsyncSession,
    *,
    since: datetime,
    limit: int,
    cursor: str | None = None,
) -> DecisionPage:
    """Decisions made at `since` or later, oldest decision first."""
    decided_at = case(
        (Incident.status == IncidentStatus.CONFIRMED, Incident.confirmed_at),
        (Incident.status == IncidentStatus.FALSE_ALARM, Incident.rejected_at),
        else_=Incident.closed_at,
    )
    query = (
        select(
            ProcessedEvent.event_id,
            Incident.id,
            Incident.status,
            decided_at,
            Incident.occurred_at,
        )
        .join(
            Incident,
            ProcessedEvent.result["incident_id"].astext == cast(Incident.id, String),
        )
        # A decided incident without its time (not written by the status
        # actions) is left out: NULL >= since is not true.
        .where(Incident.status.in_(DECIDED), decided_at >= since)
        .order_by(decided_at, Incident.id, ProcessedEvent.event_id)
        # One more than asked: whether there is a next page.
        .limit(limit + 1)
    )
    if cursor is not None:
        query = query.where(
            tuple_(decided_at, Incident.id, ProcessedEvent.event_id)
            > tuple_(*_decode(cursor))
        )
    rows = (await session.execute(query)).all()
    items = [
        Decision(
            event_id=event_id,
            incident_id=incident_id,
            status=status,
            decided_at=at,
            occurred_at=occurred_at,
        )
        for event_id, incident_id, status, at, occurred_at in rows[:limit]
    ]
    next_cursor = None
    if len(rows) > limit:
        last = items[-1]
        next_cursor = _encode((last.decided_at, last.incident_id, last.event_id))
    return DecisionPage(items=items, next_cursor=next_cursor)


def _encode(position: _Position) -> str:
    decided_at, incident_id, event_id = position
    data = {"at": decided_at.isoformat(), "inc": str(incident_id), "ev": str(event_id)}
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode()


def _decode(cursor: str) -> _Position:
    # Untrusted: anything that is not exactly what _encode makes is refused.
    try:
        loaded: Any = json.loads(base64.urlsafe_b64decode(cursor.encode()))
        if not isinstance(loaded, dict) or set(loaded) != {"at", "inc", "ev"}:
            raise InvalidCursor("cursor is not valid")
        at, inc, ev = loaded["at"], loaded["inc"], loaded["ev"]
        if not all(isinstance(value, str) for value in (at, inc, ev)):
            raise InvalidCursor("cursor is not valid")
        decided_at = datetime.fromisoformat(at)
        position = (decided_at, uuid.UUID(inc), uuid.UUID(ev))
    except (ValueError, binascii.Error) as error:
        raise InvalidCursor("cursor is not valid") from error
    if decided_at.tzinfo is None:
        raise InvalidCursor("cursor is not valid")
    return position
