"""Diagnostics: backlog, rejected events, workers, ML nodes (SRS §8.10, §18.6)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, DeadLetter, Timer
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.incident import TimerKind, TimerState
from app.domain.worker import WorkerName
from app.services.diagnostics import (
    dead_letter_counts,
    node_reports,
    timer_backlog,
    worker_reports,
)
from app.services.worker_status import save_worker_status

NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
HASH = "a" * 64
SKEW_WARN = timedelta(seconds=2)


def seconds(value: float) -> timedelta:
    return timedelta(seconds=value)


# Timer backlog


async def add_timer(
    session: AsyncSession,
    incident_id: uuid.UUID,
    kind: TimerKind,
    *,
    late: float,
    state: TimerState = TimerState.PENDING,
) -> None:
    session.add(
        Timer(
            incident_id=incident_id,
            kind=kind,
            state=state,
            deadline_at=NOW - seconds(late),
            fired_at=NOW if state is TimerState.FIRED else None,
        )
    )
    await session.flush()


async def test_no_backlog(db_session: AsyncSession) -> None:
    backlog = await timer_backlog(db_session, now=NOW)

    assert (backlog.late, backlog.oldest_deadline_at) == (0, None)


async def test_only_pending_timers_well_past_their_deadline_are_late(
    db_session: AsyncSession, incident_id: uuid.UUID
) -> None:
    # Due a moment ago: the next tick fires it, not late yet.
    await add_timer(db_session, incident_id, TimerKind.ESCALATION, late=5)
    await add_timer(db_session, incident_id, TimerKind.SUSPICION_TIMEOUT, late=5.1)
    await add_timer(
        db_session, incident_id, TimerKind.ESCALATION, late=60, state=TimerState.FIRED
    )
    await add_timer(
        db_session,
        incident_id,
        TimerKind.SUSPICION_TIMEOUT,
        late=90,
        state=TimerState.CANCELLED,
    )

    backlog = await timer_backlog(db_session, now=NOW)

    assert (backlog.late, backlog.oldest_deadline_at) == (1, NOW - seconds(5.1))


# Dead letters


async def add_dead_letter(session: AsyncSession, code: str, *, ago: timedelta) -> None:
    session.add(
        DeadLetter(
            received_at=NOW - ago,
            topic="videoanalytics/v1/cameras/cam-01/events",
            failure_code=code,
            payload_hash=HASH,
        )
    )
    await session.flush()


async def test_dead_letters_counted_by_failure_code(db_session: AsyncSession) -> None:
    await add_dead_letter(db_session, "UNKNOWN_CAMERA", ago=timedelta(days=2))
    await add_dead_letter(db_session, "UNKNOWN_CAMERA", ago=timedelta(hours=1))
    await add_dead_letter(db_session, "UNKNOWN_CAMERA", ago=seconds(10))
    await add_dead_letter(
        db_session, "MALFORMED_JSON", ago=timedelta(hours=1, seconds=1)
    )

    counts = await dead_letter_counts(db_session, now=NOW)

    assert [
        (c.failure_code, c.total, c.last_hour, c.last_received_at) for c in counts
    ] == [
        ("MALFORMED_JSON", 1, 0, NOW - timedelta(hours=1, seconds=1)),
        ("UNKNOWN_CAMERA", 3, 2, NOW - seconds(10)),
    ]


async def test_no_dead_letters(db_session: AsyncSession) -> None:
    assert await dead_letter_counts(db_session, now=NOW) == []


# Workers


async def test_every_worker_is_listed_even_before_its_first_report(
    db_session: AsyncSession,
) -> None:
    started = NOW - timedelta(hours=2)
    await save_worker_status(
        db_session,
        WorkerName.EVENTS,
        started_at=started,
        now=NOW - seconds(3),
        broker_connected=False,
        last_event_at=NOW - timedelta(minutes=7),
    )

    events, timers = await worker_reports(db_session, now=NOW)

    assert (events.worker, events.running, events.started_at) == (
        WorkerName.EVENTS,
        True,
        started,
    )
    assert (events.reported_at, events.broker_connected, events.last_event_at) == (
        NOW - seconds(3),
        False,
        NOW - timedelta(minutes=7),
    )
    assert (timers.worker, timers.running, timers.reported_at) == (
        WorkerName.TIMERS,
        False,
        None,
    )


@pytest.mark.parametrize(("ago", "running"), [(15, True), (15.1, False)])
async def test_running_as_health_says(
    db_session: AsyncSession, ago: float, running: bool
) -> None:
    await save_worker_status(
        db_session, WorkerName.TIMERS, started_at=NOW, now=NOW - seconds(ago)
    )

    reports = await worker_reports(db_session, now=NOW)

    assert reports[1].running is running


# ML nodes


async def add_node(
    session: AsyncSession, node_id: str, *, sent_before: float | None
) -> None:
    seen = NOW - seconds(1)
    session.add(
        AnalyticsNode(
            node_id=node_id,
            run_id=f"{node_id}-run-1",
            status=AnalyticsNodeStatus.LOST,
            lost_reason=AnalyticsLossReason.HEARTBEAT_TIMEOUT,
            status_changed_at=NOW,
            last_seen_at=seen,
            last_sent_at=None if sent_before is None else seen - seconds(sent_before),
            model_version="fight-1.3.0",
            cameras=[{"camera_id": "cam-01", "status": "online", "rules": {}}],
            dropped_stale=4,
        )
    )
    await session.flush()


@pytest.mark.parametrize(
    ("sent_before", "skew", "warning"),
    [
        (0.25, 0.25, False),
        (2, 2.0, False),
        (2.5, 2.5, True),  # ML's clock behind
        (-3, -3.0, True),  # ML's clock ahead
        (None, None, False),  # no online heartbeat to compare
    ],
)
async def test_clock_skew_of_each_node(
    db_session: AsyncSession,
    sent_before: float | None,
    skew: float | None,
    warning: bool,
) -> None:
    await add_node(db_session, "ml-node-1", sent_before=sent_before)

    (node,) = await node_reports(db_session, skew_warn=SKEW_WARN)

    assert (node.clock_skew_seconds, node.clock_skew_warning) == (skew, warning)


async def test_nodes_in_order_with_what_they_reported(
    db_session: AsyncSession,
) -> None:
    await add_node(db_session, "node-b", sent_before=0)
    await add_node(db_session, "node-a", sent_before=0)

    first, second = await node_reports(db_session, skew_warn=SKEW_WARN)

    assert (first.node_id, second.node_id) == ("node-a", "node-b")
    assert (first.run_id, first.status, first.lost_reason) == (
        "node-a-run-1",
        AnalyticsNodeStatus.LOST,
        AnalyticsLossReason.HEARTBEAT_TIMEOUT,
    )
    assert (first.model_version, first.dropped_stale) == ("fight-1.3.0", 4)
    assert first.cameras == [{"camera_id": "cam-01", "status": "online", "rules": {}}]
