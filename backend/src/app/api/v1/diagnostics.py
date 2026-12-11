"""Diagnostics (SRS §8.10, §10 row 25): the details behind /health/ready.

Row 25 splits it by role:
- HOS, incident-related: the timer backlog and rejected events (counts).
- ADM, camera and system: the same, plus the workers, the ML nodes and the
  events' clock skew per camera (SRS §6.6).
A part the role may not see is null. Nothing names an incident or a person.
"""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from app.api.deps import SessionDep, SettingsDep, require
from app.auth.permissions import Permission, has_permission
from app.db.models import User
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.worker import WorkerName
from app.services.diagnostics import (
    SKEW_WINDOW,
    clock_skew_by_camera,
    dead_letter_counts,
    node_reports,
    timer_backlog,
    worker_reports,
)

router = APIRouter(prefix="/diagnostics", tags=["diagnostics"])

ViewDiagnostics = Annotated[
    User,
    Depends(require(Permission.HEALTH_VIEW_INCIDENTS, Permission.HEALTH_VIEW_SYSTEM)),
]


class TimerBacklogOut(BaseModel):
    # Pending timers more than 5 s past their deadline (escalations late).
    late: int
    oldest_deadline_at: datetime | None


class DeadLetterCountOut(BaseModel):
    # Why ML's events were refused (SRS §7.5), e.g. UNKNOWN_CAMERA.
    failure_code: str
    total: int
    last_hour: int
    last_received_at: datetime


class WorkerOut(BaseModel):
    worker: WorkerName
    running: bool
    started_at: datetime | None
    reported_at: datetime | None
    # Events worker only (BE-FR-09).
    broker_connected: bool | None
    last_event_at: datetime | None


class NodeOut(BaseModel):
    node_id: str
    run_id: str
    status: AnalyticsNodeStatus
    lost_reason: AnalyticsLossReason | None
    last_seen_at: datetime
    model_version: str | None
    clock_skew_seconds: float | None
    # Above CLOCK_SKEW_WARN_SECONDS (SRS §6.6, F10).
    clock_skew_warning: bool
    dropped_stale: int | None
    cameras: list[dict[str, Any]]


class CameraSkewOut(BaseModel):
    camera_code: str
    records: int
    # Furthest from zero, with its sign: + ML's clock behind (or the event
    # late), - ML's clock ahead.
    largest_skew_seconds: float
    # The hour (UTC) of the latest record; never its exact time.
    last_hour: datetime


class ClockSkewOut(BaseModel):
    # Events whose occurred_at and received_at differ by more than this are
    # recorded and counted (CLOCK_SKEW_WARN_SECONDS, OQ-16).
    warn_seconds: int
    # The summary covers records received since then (24 h).
    since: datetime
    cameras: list[CameraSkewOut]


class DiagnosticsOut(BaseModel):
    checked_at: datetime
    timers: TimerBacklogOut
    dead_letters: list[DeadLetterCountOut]
    # Administrator only; null for the Head of Security.
    workers: list[WorkerOut] | None
    ml_nodes: list[NodeOut] | None
    clock_skew: ClockSkewOut | None


@router.get("")
async def diagnostics(
    session: SessionDep, settings: SettingsDep, user: ViewDiagnostics
) -> DiagnosticsOut:
    now = datetime.now(UTC)
    backlog = await timer_backlog(session, now=now)
    dead_letters = await dead_letter_counts(session, now=now)
    system = has_permission(user.role, Permission.HEALTH_VIEW_SYSTEM)
    skew_warn = timedelta(seconds=settings.clock_skew_warn_seconds)
    workers = await worker_reports(session, now=now) if system else None
    nodes = await node_reports(session, skew_warn=skew_warn) if system else None
    skews = (
        await clock_skew_by_camera(session, now=now, warn=skew_warn) if system else None
    )
    # Field by field: a field added to a report later must not reach a
    # response by itself.
    return DiagnosticsOut(
        checked_at=now,
        timers=TimerBacklogOut(
            late=backlog.late, oldest_deadline_at=backlog.oldest_deadline_at
        ),
        dead_letters=[
            DeadLetterCountOut(
                failure_code=count.failure_code,
                total=count.total,
                last_hour=count.last_hour,
                last_received_at=count.last_received_at,
            )
            for count in dead_letters
        ],
        workers=None
        if workers is None
        else [
            WorkerOut(
                worker=report.worker,
                running=report.running,
                started_at=report.started_at,
                reported_at=report.reported_at,
                broker_connected=report.broker_connected,
                last_event_at=report.last_event_at,
            )
            for report in workers
        ],
        ml_nodes=None
        if nodes is None
        else [
            NodeOut(
                node_id=node.node_id,
                run_id=node.run_id,
                status=node.status,
                lost_reason=node.lost_reason,
                last_seen_at=node.last_seen_at,
                model_version=node.model_version,
                clock_skew_seconds=node.clock_skew_seconds,
                clock_skew_warning=node.clock_skew_warning,
                dropped_stale=node.dropped_stale,
                cameras=node.cameras,
            )
            for node in nodes
        ],
        clock_skew=None
        if skews is None
        else ClockSkewOut(
            warn_seconds=settings.clock_skew_warn_seconds,
            since=now - SKEW_WINDOW,
            cameras=[
                CameraSkewOut(
                    camera_code=skew.camera_code,
                    records=skew.records,
                    largest_skew_seconds=skew.largest_skew_seconds,
                    last_hour=skew.last_hour,
                )
                for skew in skews
            ],
        ),
    )
