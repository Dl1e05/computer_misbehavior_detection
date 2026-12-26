import base64
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, Incident
from app.domain.incident import IncidentStatus, IncidentType, severity_for
from app.services.incident_queries import (
    FeedFilters,
    FeedSort,
    feed,
)
from app.services.paging import InvalidCursor

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
MakeCamera = Callable[[str], Awaitable[Camera]]
ALL = FeedFilters()


@pytest.fixture
def make(
    db_session: AsyncSession, camera_id: uuid.UUID, zone_id: uuid.UUID
) -> Callable[..., Awaitable[Incident]]:
    """An incident of this type, `minutes` after T0; severity from its type."""

    async def create(
        incident_type: IncidentType,
        minutes: float,
        *,
        status: IncidentStatus = IncidentStatus.NEW,
        camera: uuid.UUID | None = None,
        received_minutes: float | None = None,
    ) -> Incident:
        """`minutes`: when it happened (ML clock); received: when BE got it,
        the same moment unless given."""
        received = minutes if received_minutes is None else received_minutes
        incident = Incident(
            incident_type=incident_type,
            severity=severity_for(incident_type),
            status=status,
            camera_id=camera or camera_id,
            # zone_intrusion needs a zone (database CHECK).
            zone_id=zone_id if incident_type is IncidentType.ZONE_INTRUSION else None,
            occurred_at=T0 + timedelta(minutes=minutes),
            created_received_at=T0 + timedelta(minutes=received),
            model_version="test-model-1",
        )
        db_session.add(incident)
        await db_session.flush()
        return incident

    return create


Make = Callable[..., Awaitable[Incident]]


async def ids(session: AsyncSession, filters: FeedFilters = ALL) -> list[uuid.UUID]:
    result = await feed(session, filters, limit=200)
    return [row.incident.id for row in result.rows]


# Order (BE-FR-20)


async def test_critical_first_then_newest(db_session: AsyncSession, make: Make) -> None:
    old_fire = await make(IncidentType.FIRE, 1)
    zone = await make(IncidentType.ZONE_INTRUSION, 9)  # medium, newest of all
    fall = await make(IncidentType.FALL, 5)
    new_fight = await make(IncidentType.FIGHT, 3)

    assert await ids(db_session) == [new_fight.id, old_fire.id, fall.id, zone.id]


async def test_newest_order_ignores_severity(
    db_session: AsyncSession, make: Make
) -> None:
    fire = await make(IncidentType.FIRE, 1)
    zone = await make(IncidentType.ZONE_INTRUSION, 9)
    taken = await make(IncidentType.OBJECT_TAKEN, 7)
    fall = await make(IncidentType.FALL, 5)

    result = await feed(db_session, ALL, limit=200, sort=FeedSort.NEWEST)

    shown = [row.incident.id for row in result.rows]
    assert shown == [zone.id, taken.id, fall.id, fire.id]


async def test_newest_means_received_last_not_happened_last(
    db_session: AsyncSession, make: Make
) -> None:
    # A fire whose camera clock is 10 minutes behind: it happened "earlier"
    # by its own clock but arrived last. It is the newest alarm (SRS §6.1).
    on_time = await make(IncidentType.FIRE, 5)
    late = await make(IncidentType.FIRE, -5, received_minutes=6)

    assert await ids(db_session) == [late.id, on_time.id]


async def test_time_filter_uses_when_it_happened(
    db_session: AsyncSession, make: Make
) -> None:
    # "Incidents between 9:00 and 9:10" means when they happened, whenever
    # they arrived. Each one is on the other side of the window by its
    # received time, so both ends of the range are checked.
    happened_inside = await make(IncidentType.FALL, 5, received_minutes=-30)
    await make(IncidentType.FALL, 30, received_minutes=5)

    window = FeedFilters(occurred_from=T0, occurred_to=T0 + timedelta(minutes=10))
    assert await ids(db_session, window) == [happened_inside.id]


async def test_feed_loads_no_camera_secrets(
    db_session: AsyncSession, make: Make
) -> None:
    # The source address can hold a password (§8.3): not even loaded.
    await make(IncidentType.FALL, 1)
    (row,) = (await feed(db_session, ALL, limit=10)).rows
    assert not hasattr(row.camera, "source_ref")
    assert not hasattr(row.camera, "access_settings")


async def test_same_moment_still_has_a_fixed_order(
    db_session: AsyncSession, make: Make
) -> None:
    # Without a tie-breaker the database may return them in any order, and
    # a page boundary between them would repeat or skip one.
    same = [await make(IncidentType.FALL, 1) for _ in range(4)]
    expected = sorted((incident.id for incident in same), reverse=True)

    assert await ids(db_session) == expected
    assert await ids(db_session) == expected


async def test_suspicions_are_in_the_feed(db_session: AsyncSession, make: Make) -> None:
    suspected = await make(IncidentType.FIGHT, 1, status=IncidentStatus.SUSPECTED)
    assert await ids(db_session) == [suspected.id]


# Filters


async def test_filter_by_status(db_session: AsyncSession, make: Make) -> None:
    new = await make(IncidentType.FALL, 1)
    await make(IncidentType.FALL, 2, status=IncidentStatus.IN_PROGRESS)
    closed = await make(IncidentType.FALL, 3, status=IncidentStatus.FALSE_ALARM)

    statuses = frozenset({IncidentStatus.NEW, IncidentStatus.FALSE_ALARM})
    assert await ids(db_session, FeedFilters(statuses=statuses)) == [closed.id, new.id]


async def test_filter_by_type(db_session: AsyncSession, make: Make) -> None:
    fall = await make(IncidentType.FALL, 1)
    await make(IncidentType.FIRE, 2)

    types = frozenset({IncidentType.FALL})
    assert await ids(db_session, FeedFilters(incident_types=types)) == [fall.id]


async def test_filter_by_camera(
    db_session: AsyncSession, make: Make, make_camera: MakeCamera
) -> None:
    other = await make_camera("cam-02")
    await make(IncidentType.FALL, 1)
    there = await make(IncidentType.FALL, 2, camera=other.id)

    assert await ids(db_session, FeedFilters(camera_id=other.id)) == [there.id]


async def test_time_range_includes_its_start_not_its_end(
    db_session: AsyncSession, make: Make
) -> None:
    # Day after day, an incident at midnight is counted once.
    before = await make(IncidentType.FALL, 9.99)
    at_start = await make(IncidentType.FALL, 10)
    at_end = await make(IncidentType.FALL, 20)
    del before, at_end

    window = FeedFilters(
        occurred_from=T0 + timedelta(minutes=10),
        occurred_to=T0 + timedelta(minutes=20),
    )
    assert await ids(db_session, window) == [at_start.id]


# Pages


async def walk(
    session: AsyncSession, filters: FeedFilters = ALL, *, limit: int
) -> list[list[uuid.UUID]]:
    """Every page, following the cursor to the end."""
    pages: list[list[uuid.UUID]] = []
    cursor = None
    while True:
        result = await feed(session, filters, limit=limit, cursor=cursor)
        pages.append([row.incident.id for row in result.rows])
        if result.next_cursor is None:
            return pages
        cursor = result.next_cursor


async def test_pages_together_are_the_whole_feed(
    db_session: AsyncSession, make: Make
) -> None:
    for minutes, incident_type in enumerate(
        [IncidentType.FALL, IncidentType.FIRE, IncidentType.ZONE_INTRUSION] * 3
    ):
        await make(incident_type, minutes)
    # Two at the same moment, so a page boundary can fall between them.
    await make(IncidentType.FALL, 4)

    pages = await walk(db_session, limit=2)

    assert [len(page) for page in pages] == [2, 2, 2, 2, 2]
    assert [i for page in pages for i in page] == await ids(db_session)


async def test_page_boundary_inside_a_same_moment_group_skips_nothing(
    db_session: AsyncSession, make: Make
) -> None:
    # Five at one moment, pages of two: the boundaries fall inside the group,
    # where only the id tells the cursor where to go on.
    same = [await make(IncidentType.FALL, 1) for _ in range(5)]

    pages = await walk(db_session, limit=2)

    assert [len(page) for page in pages] == [2, 2, 1]
    shown = [i for page in pages for i in page]
    assert shown == sorted((incident.id for incident in same), reverse=True)


async def test_newest_pages_together_are_the_whole_feed(
    db_session: AsyncSession, make: Make
) -> None:
    for minutes, incident_type in enumerate(
        [IncidentType.FALL, IncidentType.FIRE, IncidentType.ZONE_INTRUSION] * 2
    ):
        await make(incident_type, minutes)
    # Three at one moment and of different severity, across page boundaries.
    await make(IncidentType.FIRE, 3)
    await make(IncidentType.ZONE_INTRUSION, 3)
    whole = await feed(db_session, ALL, limit=200, sort=FeedSort.NEWEST)

    shown: list[uuid.UUID] = []
    cursor = None
    while True:
        page = await feed(db_session, ALL, limit=2, cursor=cursor, sort=FeedSort.NEWEST)
        shown += [row.incident.id for row in page.rows]
        cursor = page.next_cursor
        if cursor is None:
            break

    assert shown == [row.incident.id for row in whole.rows]
    assert len(shown) == 8


@pytest.mark.parametrize("made_for", list(FeedSort))
async def test_cursor_of_another_order_is_refused(
    db_session: AsyncSession, make: Make, made_for: FeedSort
) -> None:
    for minutes in range(3):
        await make(IncidentType.FALL, minutes)
    (other,) = set(FeedSort) - {made_for}
    page = await feed(db_session, ALL, limit=2, sort=made_for)

    with pytest.raises(InvalidCursor):
        await feed(db_session, ALL, limit=2, cursor=page.next_cursor, sort=other)


async def test_full_last_page_needs_no_empty_extra_page(
    db_session: AsyncSession, make: Make
) -> None:
    for minutes in range(4):
        await make(IncidentType.FALL, minutes)

    assert [len(page) for page in await walk(db_session, limit=2)] == [2, 2]


async def test_new_alarm_while_scrolling_repeats_and_skips_nothing(
    db_session: AsyncSession, make: Make
) -> None:
    for minutes in range(6):
        await make(IncidentType.FALL, minutes)
    seen_before = await ids(db_session)
    first = await feed(db_session, ALL, limit=2)

    # A critical, newest alarm: first in the feed. With "skip 2" the next
    # page would show an incident of the first page again.
    await make(IncidentType.FIRE, 99)
    rest = await walk_from(db_session, first.next_cursor, limit=2)

    shown = [row.incident.id for row in first.rows] + rest
    assert shown == seen_before


async def walk_from(
    session: AsyncSession, cursor: str | None, *, limit: int
) -> list[uuid.UUID]:
    shown: list[uuid.UUID] = []
    while cursor is not None:
        result = await feed(session, ALL, limit=limit, cursor=cursor)
        shown += [row.incident.id for row in result.rows]
        cursor = result.next_cursor
    return shown


async def test_cursor_works_with_filters(db_session: AsyncSession, make: Make) -> None:
    for minutes in range(5):
        await make(IncidentType.FALL, minutes)
        await make(IncidentType.FIRE, minutes)
    falls = FeedFilters(incident_types=frozenset({IncidentType.FALL}))

    pages = await walk(db_session, falls, limit=2)

    assert [i for page in pages for i in page] == await ids(db_session, falls)


async def test_feed_row_has_its_camera(
    db_session: AsyncSession, make: Make, camera_id: uuid.UUID
) -> None:
    await make(IncidentType.FALL, 1)
    (row,) = (await feed(db_session, ALL, limit=10)).rows
    assert row.camera.id == camera_id


# Cursors come from the client: untrusted


def encoded(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode()


GOOD = {"rank": 1, "received_at": T0.isoformat(), "id": str(uuid.uuid4())}


async def test_well_formed_cursor_is_accepted(db_session: AsyncSession) -> None:
    # The bad cursors below are GOOD with one thing changed: GOOD itself
    # must pass, or they would all fail for the same wrong reason.
    result = await feed(db_session, ALL, limit=2, cursor=encoded(GOOD))
    assert result.rows == []


@pytest.mark.parametrize(
    "cursor",
    [
        pytest.param("not base64 !!", id="not base64"),
        pytest.param(base64.urlsafe_b64encode(b"not json").decode(), id="not json"),
        pytest.param(encoded([1, 2]), id="not an object"),
        pytest.param(encoded({"rank": 1}), id="missing keys"),
        pytest.param(encoded(GOOD | {"rank": 7}), id="unknown severity"),
        pytest.param(encoded(GOOD | {"rank": True}), id="bool as rank"),
        pytest.param(encoded(GOOD | {"rank": "1"}), id="text as rank"),
        pytest.param(encoded(GOOD | {"received_at": "yesterday"}), id="bad time"),
        pytest.param(
            encoded(GOOD | {"received_at": "2026-12-01T09:00:00"}), id="no time zone"
        ),
        pytest.param(encoded(GOOD | {"received_at": 1733043600}), id="time as number"),
        pytest.param(encoded(GOOD | {"id": "x"}), id="bad id"),
        # uuid.UUID(123) fails with AttributeError, not ValueError: a 500
        # before the fix.
        pytest.param(encoded(GOOD | {"id": 123}), id="id as number"),
        pytest.param(encoded(GOOD | {"id": ["x"]}), id="id as list"),
    ],
)
async def test_bad_cursor_is_refused(db_session: AsyncSession, cursor: str) -> None:
    with pytest.raises(InvalidCursor):
        await feed(db_session, ALL, limit=2, cursor=cursor)
