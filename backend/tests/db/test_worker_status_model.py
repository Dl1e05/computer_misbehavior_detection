"""The worker_status table (SRS §8.10, §18.6, BE-FR-09)."""

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import WorkerStatus
from app.domain.worker import WorkerName

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)


def make_status(worker: WorkerName, **fields: Any) -> WorkerStatus:
    return WorkerStatus(worker=worker, started_at=NOW, reported_at=NOW, **fields)


async def test_each_worker_has_its_row(db_session: AsyncSession) -> None:
    db_session.add_all(
        [
            make_status(WorkerName.EVENTS, broker_connected=True, last_event_at=NOW),
            make_status(WorkerName.TIMERS),
        ]
    )
    await db_session.flush()
    db_session.expire_all()

    events = await db_session.get(WorkerStatus, WorkerName.EVENTS)
    timers = await db_session.get(WorkerStatus, WorkerName.TIMERS)

    assert events is not None and timers is not None
    assert (events.broker_connected, events.last_event_at) == (True, NOW)
    assert (timers.broker_connected, timers.last_event_at) == (None, None)


async def test_one_row_per_worker(db_session: AsyncSession) -> None:
    db_session.add(make_status(WorkerName.TIMERS))
    await db_session.flush()
    db_session.expunge_all()
    db_session.add(make_status(WorkerName.TIMERS))

    with pytest.raises(IntegrityError, match="pk_worker_status"):
        await db_session.flush()


@pytest.mark.parametrize(
    ("worker", "fields", "constraint"),
    [
        pytest.param(
            WorkerName.EVENTS, {}, "broker_only_for_events", id="events-no-broker"
        ),
        pytest.param(
            WorkerName.TIMERS,
            {"broker_connected": False},
            "broker_only_for_events",
            id="timers-with-broker",
        ),
        pytest.param(
            WorkerName.TIMERS,
            {"last_event_at": NOW},
            "last_event_only_for_events",
            id="timers-with-event",
        ),
    ],
)
async def test_broker_columns_belong_to_the_events_worker(
    db_session: AsyncSession,
    worker: WorkerName,
    fields: dict[str, Any],
    constraint: str,
) -> None:
    db_session.add(make_status(worker, **fields))

    with pytest.raises(IntegrityError, match=f"ck_worker_status_{constraint}"):
        await db_session.flush()


async def test_unknown_worker_is_refused(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError, match="ck_worker_status_workername"):
        await db_session.execute(
            text(
                "INSERT INTO worker_status (worker, started_at, reported_at) "
                "VALUES ('clips', now(), now())"
            )
        )
