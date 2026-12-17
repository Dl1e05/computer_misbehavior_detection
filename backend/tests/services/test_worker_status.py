"""Workers reporting on themselves (SRS §18.6)."""

from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import WorkerStatus
from app.domain.worker import WorkerName
from app.services.worker_status import save_worker_status

STARTED = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)


async def stored(session: AsyncSession, worker: WorkerName) -> WorkerStatus:
    session.expire_all()
    status = await session.get(WorkerStatus, worker)
    assert status is not None
    return status


async def test_first_report_creates_the_row(db_session: AsyncSession) -> None:
    await save_worker_status(
        db_session, WorkerName.TIMERS, started_at=STARTED, now=STARTED
    )

    status = await stored(db_session, WorkerName.TIMERS)
    assert (status.started_at, status.reported_at) == (STARTED, STARTED)


async def test_later_reports_replace_it(db_session: AsyncSession) -> None:
    later = STARTED + timedelta(seconds=5)
    event_at = STARTED + timedelta(seconds=3)
    await save_worker_status(
        db_session,
        WorkerName.EVENTS,
        started_at=STARTED,
        now=STARTED,
        broker_connected=True,
        last_event_at=event_at,
    )
    # A restart: a new start time, not connected yet, no event since. The
    # last event is still the one before the restart.
    await save_worker_status(
        db_session,
        WorkerName.EVENTS,
        started_at=later,
        now=later,
        broker_connected=False,
    )

    status = await stored(db_session, WorkerName.EVENTS)
    assert (status.started_at, status.reported_at) == (later, later)
    assert (status.broker_connected, status.last_event_at) == (False, event_at)

    newer = later + timedelta(seconds=1)
    await save_worker_status(
        db_session,
        WorkerName.EVENTS,
        started_at=later,
        now=newer,
        broker_connected=True,
        last_event_at=newer,
    )
    assert (await stored(db_session, WorkerName.EVENTS)).last_event_at == newer


async def test_workers_do_not_touch_each_others_rows(
    db_session: AsyncSession,
) -> None:
    await save_worker_status(
        db_session,
        WorkerName.EVENTS,
        started_at=STARTED,
        now=STARTED,
        broker_connected=True,
    )
    await save_worker_status(
        db_session,
        WorkerName.TIMERS,
        started_at=STARTED,
        now=STARTED + timedelta(seconds=9),
    )

    events = await stored(db_session, WorkerName.EVENTS)
    assert (events.reported_at, events.broker_connected) == (STARTED, True)
