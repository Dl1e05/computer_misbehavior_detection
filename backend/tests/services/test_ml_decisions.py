"""Operators' decisions for the ML node's feedback (SRS §8.3, §20 "New")."""

import base64
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Incident, ProcessedEvent
from app.domain.incident import IncidentStatus, IncidentType, Role, severity_for
from app.domain.state_machine import Action
from app.mqtt.events import EventLimits
from app.services.incident_actions import ActionRequest, perform
from app.services.incidents import IncidentTimings
from app.services.ingest import IngestStatus, ingest_event
from app.services.ml_decisions import Decision, decisions
from app.services.paging import InvalidCursor

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
HASH = "0" * 64
DECIDED_AT = T0 + timedelta(hours=1)


@pytest.fixture
def make(db_session: AsyncSession, camera_id: uuid.UUID) -> Any:
    """An incident `minutes` after T0 in this status, with its events."""

    async def create(
        status: IncidentStatus,
        minutes: float = 0,
        *,
        events: int = 1,
        incident_type: IncidentType = IncidentType.FALL,
    ) -> tuple[Incident, list[uuid.UUID]]:
        incident = Incident(
            incident_type=incident_type,
            severity=severity_for(incident_type),
            status=status,
            camera_id=camera_id,
            occurred_at=T0 + timedelta(minutes=minutes),
            created_received_at=T0 + timedelta(minutes=minutes),
            model_version="test-model-1",
            # Each status's own time, as the status actions set them.
            confirmed_at=DECIDED_AT,
            rejected_at=DECIDED_AT + timedelta(minutes=1),
            closed_at=DECIDED_AT + timedelta(minutes=2),
            # A closed incident needs its measures (database CHECK).
            measures="Guard sent" if status is IncidentStatus.CLOSED else None,
        )
        db_session.add(incident)
        await db_session.flush()
        ids = [uuid.uuid4() for _ in range(events)]
        for event_id in ids:
            db_session.add(
                ProcessedEvent(
                    event_id=event_id,
                    payload_hash=HASH,
                    result={"outcome": "accepted", "incident_id": str(incident.id)},
                )
            )
        await db_session.flush()
        return incident, ids

    return create


async def all_items(session: AsyncSession, since: datetime = T0) -> list[Decision]:
    return (await decisions(session, since=since, limit=200)).items


# What is listed


@pytest.mark.parametrize(
    ("status", "decided_at"),
    [
        (IncidentStatus.CONFIRMED, DECIDED_AT),
        (IncidentStatus.FALSE_ALARM, DECIDED_AT + timedelta(minutes=1)),
        (IncidentStatus.CLOSED, DECIDED_AT + timedelta(minutes=2)),
    ],
)
async def test_a_persons_decision_is_listed_with_its_time(
    db_session: AsyncSession, make: Any, status: IncidentStatus, decided_at: datetime
) -> None:
    incident, (event_id,) = await make(status)

    assert await all_items(db_session) == [
        Decision(
            event_id=event_id,
            incident_id=incident.id,
            status=status,
            decided_at=decided_at,
            occurred_at=incident.occurred_at,
        )
    ]


@pytest.mark.parametrize(
    "status",
    [
        IncidentStatus.SUSPECTED,
        IncidentStatus.NEW,
        IncidentStatus.IN_PROGRESS,
        # The suspicion timer decided that, not a person.
        IncidentStatus.NOT_CONFIRMED,
    ],
)
async def test_no_decision_by_a_person_is_not_listed(
    db_session: AsyncSession, make: Any, status: IncidentStatus
) -> None:
    incident_type = (
        IncidentType.FIGHT
        if status in (IncidentStatus.SUSPECTED, IncidentStatus.NOT_CONFIRMED)
        else IncidentType.FALL
    )
    await make(status, incident_type=incident_type)

    assert await all_items(db_session) == []


async def test_every_event_of_the_incident_is_listed(
    db_session: AsyncSession, make: Any
) -> None:
    # The first event and its repeats: ML labels each alarm it sent.
    incident, event_ids = await make(IncidentStatus.CONFIRMED, events=3)

    items = await all_items(db_session)

    assert sorted(item.event_id for item in items) == sorted(event_ids)
    assert {item.incident_id for item in items} == {incident.id}


async def test_events_of_other_incidents_are_not_mixed_in(
    db_session: AsyncSession, make: Any
) -> None:
    confirmed, (confirmed_event,) = await make(IncidentStatus.CONFIRMED, 1)
    await make(IncidentStatus.IN_PROGRESS, 2)
    rejected, (rejected_event,) = await make(IncidentStatus.FALSE_ALARM, 3)

    items = await all_items(db_session)

    assert [(i.event_id, i.incident_id) for i in items] == [
        (confirmed_event, confirmed.id),
        (rejected_event, rejected.id),
    ]


async def test_since_is_on_when_the_incident_happened(
    db_session: AsyncSession, make: Any
) -> None:
    await make(IncidentStatus.CONFIRMED, 4)
    at_since, _ = await make(IncidentStatus.CONFIRMED, 5)
    later, _ = await make(IncidentStatus.CONFIRMED, 6)

    items = await all_items(db_session, since=T0 + timedelta(minutes=5))

    # `since` itself is included.
    assert [item.incident_id for item in items] == [at_since.id, later.id]


async def test_an_event_past_retention_is_no_longer_offered(
    db_session: AsyncSession, make: Any
) -> None:
    _, (gone, kept) = await make(IncidentStatus.CONFIRMED, events=2)
    await db_session.execute(
        delete(ProcessedEvent).where(ProcessedEvent.event_id == gone)
    )

    assert [item.event_id for item in await all_items(db_session)] == [kept]


async def test_other_results_are_not_matched(
    db_session: AsyncSession, make: Any
) -> None:
    # A processed event whose result names no incident.
    await make(IncidentStatus.CONFIRMED, events=0)
    db_session.add(
        ProcessedEvent(
            event_id=uuid.uuid4(), payload_hash=HASH, result={"outcome": "x"}
        )
    )
    await db_session.flush()

    assert await all_items(db_session) == []


# Paging


async def test_pages_follow_one_another_without_gaps_or_repeats(
    db_session: AsyncSession, make: Any
) -> None:
    expected: list[uuid.UUID] = []
    # Two incidents at the same moment, with several events each: the
    # cursor must hold the incident and the event, not only the time.
    for minutes, events in ((1, 3), (1, 2), (2, 1), (3, 2)):
        _, ids = await make(IncidentStatus.CONFIRMED, minutes, events=events)
        expected += ids

    seen: list[Decision] = []
    sizes: list[int] = []
    cursor = None
    for _ in range(10):
        page = await decisions(db_session, since=T0, limit=2, cursor=cursor)
        seen += page.items
        sizes.append(len(page.items))
        cursor = page.next_cursor
        if cursor is None:
            break

    # 8 events, 2 a page: never more than the limit.
    assert sizes == [2, 2, 2, 2]

    assert len(seen) == len(expected)
    assert sorted(item.event_id for item in seen) == sorted(expected)
    order = [(i.occurred_at, i.incident_id, i.event_id) for i in seen]
    assert order == sorted(order)


async def test_a_full_last_page_has_no_next_cursor(
    db_session: AsyncSession, make: Any
) -> None:
    await make(IncidentStatus.CONFIRMED, events=2)

    page = await decisions(db_session, since=T0, limit=2)

    assert len(page.items) == 2
    assert page.next_cursor is None


def encoded(data: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(data).encode()).decode()


GOOD = {"at": T0.isoformat(), "inc": str(uuid.uuid4()), "ev": str(uuid.uuid4())}


@pytest.mark.parametrize(
    "cursor",
    [
        pytest.param("not base64 at all!", id="not base64"),
        pytest.param(encoded([1, 2, 3]), id="not an object"),
        pytest.param(encoded(GOOD | {"extra": 1}), id="extra key"),
        pytest.param(
            encoded({k: v for k, v in GOOD.items() if k != "ev"}), id="key missing"
        ),
        pytest.param(encoded(GOOD | {"at": 5}), id="time not text"),
        pytest.param(encoded(GOOD | {"at": "yesterday"}), id="time not a time"),
        pytest.param(encoded(GOOD | {"at": "2026-12-01T09:00:00"}), id="no timezone"),
        pytest.param(encoded(GOOD | {"inc": "inc-1"}), id="incident not a uuid"),
        pytest.param(encoded(GOOD | {"ev": None}), id="event null"),
    ],
)
async def test_a_cursor_not_made_here_is_refused(
    db_session: AsyncSession, cursor: str
) -> None:
    with pytest.raises(InvalidCursor):
        await decisions(db_session, since=T0, limit=10, cursor=cursor)


# With the real ingest and the real status actions


async def test_a_real_event_and_a_real_decision(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # What ingest writes and what the status actions set, not rows built to
    # match the query.
    event_id = uuid.uuid4()
    received = datetime(2026, 12, 2, 10, 0, 5, tzinfo=UTC)
    raw = json.dumps(
        {
            "schema_version": "1.0",
            "event_id": str(event_id),
            "event_type": "detection",
            "camera_id": "cam-01",
            "occurred_at": "2026-12-02T10:00:04.000Z",
            "incident_type": "fall",
            "run_id": "run-1",
            "model_version": "fall-1.0",
            "participants": [{"track_id": 3, "confidence": 0.9}],
        }
    ).encode()
    outcome = await ingest_event(
        db_session,
        raw,
        topic="videoanalytics/v1/cameras/cam-01/events",
        limits=EventLimits(received_at=received, max_future=timedelta(seconds=60)),
        timings=IncidentTimings(
            suspicion=timedelta(seconds=10),
            escalation=timedelta(seconds=30),
            clip_pre_roll=timedelta(seconds=5),
            clip_post_roll=timedelta(seconds=5),
            clock_skew_warn=timedelta(seconds=2),
            repeat_window=timedelta(seconds=60),
        ),
    )
    assert outcome.status is IngestStatus.ACCEPTED
    assert outcome.result is not None
    incident_id = uuid.UUID(outcome.result["incident_id"])
    since = datetime(2026, 12, 2, 10, 0, tzinfo=UTC)
    assert await all_items(db_session, since) == []  # NEW: not decided yet

    operator = uuid.uuid4()
    decided = received + timedelta(minutes=2)
    for action, expected in (
        (Action.TAKE_INTO_WORK, IncidentStatus.NEW),
        (Action.REJECT, IncidentStatus.IN_PROGRESS),
    ):
        await perform(
            db_session,
            incident_id,
            ActionRequest(action=action, expected_status=expected, text="a shadow"),
            actor_id=operator,
            actor_role=Role.OPERATOR,
            now=decided,
            request_id="req-1",
        )

    (item,) = await all_items(db_session, since)
    assert (item.event_id, item.incident_id, item.status) == (
        event_id,
        incident_id,
        IncidentStatus.FALSE_ALARM,
    )
    assert item.decided_at == decided
