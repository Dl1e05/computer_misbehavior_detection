"""Diagnostics: what health only says ok or not about (SRS §8.10, §18.6).

Counts and times, read from the database: the timer backlog, rejected
events, the workers' own reports and the ML nodes' heartbeats. Nothing here
names an incident or a person.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, DeadLetter, Timer, WorkerStatus
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.incident import TimerState
from app.domain.worker import WorkerName
from app.services.health import WORKER_SILENT_AFTER

# The timers worker fires every second; a pending timer this far past its
# deadline is late: the worker is down, slow, or fails on it.
TIMER_LATE_AFTER = timedelta(seconds=5)
# Dead letters counted since then too, to see growth (SRS §18.6).
RECENT = timedelta(hours=1)


@dataclass(frozen=True)
class TimerBacklog:
    # Pending timers more than TIMER_LATE_AFTER past their deadline.
    late: int
    oldest_deadline_at: datetime | None


@dataclass(frozen=True)
class DeadLetterCount:
    failure_code: str
    total: int
    last_hour: int
    last_received_at: datetime


@dataclass(frozen=True)
class WorkerReport:
    worker: WorkerName
    # Reported within WORKER_SILENT_AFTER, as health says.
    running: bool
    # None: never reported.
    started_at: datetime | None
    reported_at: datetime | None
    broker_connected: bool | None
    last_event_at: datetime | None


@dataclass(frozen=True)
class NodeReport:
    node_id: str
    run_id: str
    status: AnalyticsNodeStatus
    lost_reason: AnalyticsLossReason | None
    last_seen_at: datetime
    model_version: str | None
    # BE's receive time minus ML's sent_at, of the last heartbeat: ML's
    # clock behind (or a slow network) if positive, ahead if negative.
    clock_skew_seconds: float | None
    clock_skew_warning: bool
    dropped_stale: int | None
    # As ML sent them: [{"camera_id", "status", "rules"}].
    cameras: list[dict[str, Any]]


async def timer_backlog(session: AsyncSession, *, now: datetime) -> TimerBacklog:
    late, oldest = (
        await session.execute(
            select(func.count(), func.min(Timer.deadline_at)).where(
                Timer.state == TimerState.PENDING,
                Timer.deadline_at < now - TIMER_LATE_AFTER,
            )
        )
    ).one()
    return TimerBacklog(late=late, oldest_deadline_at=oldest)


async def dead_letter_counts(
    session: AsyncSession, *, now: datetime
) -> list[DeadLetterCount]:
    rows = await session.execute(
        select(
            DeadLetter.failure_code,
            func.count(),
            func.count().filter(DeadLetter.received_at >= now - RECENT),
            func.max(DeadLetter.received_at),
        )
        .group_by(DeadLetter.failure_code)
        .order_by(DeadLetter.failure_code)
    )
    return [
        DeadLetterCount(
            failure_code=code, total=total, last_hour=recent, last_received_at=last
        )
        for code, total, recent, last in rows
    ]


async def worker_reports(session: AsyncSession, *, now: datetime) -> list[WorkerReport]:
    """Every worker, also one that never reported."""
    stored = {
        status.worker: status for status in await session.scalars(select(WorkerStatus))
    }
    reports = []
    for worker in WorkerName:
        status = stored.get(worker)
        if status is None:
            reports.append(
                WorkerReport(
                    worker=worker,
                    running=False,
                    started_at=None,
                    reported_at=None,
                    broker_connected=None,
                    last_event_at=None,
                )
            )
            continue
        reports.append(
            WorkerReport(
                worker=worker,
                running=now - status.reported_at <= WORKER_SILENT_AFTER,
                started_at=status.started_at,
                reported_at=status.reported_at,
                broker_connected=status.broker_connected,
                last_event_at=status.last_event_at,
            )
        )
    return reports


async def node_reports(
    session: AsyncSession, *, skew_warn: timedelta
) -> list[NodeReport]:
    nodes = await session.scalars(select(AnalyticsNode).order_by(AnalyticsNode.node_id))
    reports = []
    for node in nodes:
        skew = (
            None if node.last_sent_at is None else node.last_seen_at - node.last_sent_at
        )
        reports.append(
            NodeReport(
                node_id=node.node_id,
                run_id=node.run_id,
                status=node.status,
                lost_reason=node.lost_reason,
                last_seen_at=node.last_seen_at,
                model_version=node.model_version,
                clock_skew_seconds=None if skew is None else skew.total_seconds(),
                clock_skew_warning=skew is not None and abs(skew) > skew_warn,
                dropped_stale=node.dropped_stale,
                cameras=node.cameras,
            )
        )
    return reports
