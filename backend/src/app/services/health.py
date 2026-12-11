"""Readiness: is the system able to do its job? (SRS §8.10, §18.6)

Everything is read from the database: the workers report there on
themselves (services.worker_status), ML's heartbeats are there
(analytics_state). So the check needs no connection of its own to the
broker, and shows a dead worker too, not only a dead broker.

Only the database decides "ready": without it the API can do nothing. A
dead worker, a lost broker or lost analytics make the system "degraded"
instead: the screens still work, and show the existing incidents.
"""

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Literal

from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.errors import describe, is_database_unavailable
from app.db.models import AnalyticsState, WorkerStatus
from app.db.schema import SCHEMA_REVISION
from app.domain.analytics import AnalyticsStatus
from app.domain.worker import WorkerName
from app.services.worker_status import REPORT_EVERY

logger = logging.getLogger(__name__)

# A worker that has not reported for this long is down: three missed
# reports, so one slow write is not an alarm.
WORKER_SILENT_AFTER = timedelta(seconds=3 * REPORT_EVERY)
# A database that does not answer within this is unreachable: a health
# check must answer, not hang with the database.
DATABASE_TIMEOUT = 3.0  # seconds

_VERSION = text("SELECT version_num FROM alembic_version")
# The database refused to show the version: the table is missing, or the
# grant to read it is (an older schema).
_NO_VERSION_SQLSTATES = frozenset({"42P01", "42501"})


class ComponentStatus(StrEnum):
    OK = "ok"
    # database: no answer.
    UNREACHABLE = "unreachable"
    # database: not at the version this code needs.
    WRONG_SCHEMA = "wrong_schema"
    # a worker: no report for WORKER_SILENT_AFTER.
    DOWN = "down"
    # broker: the events worker runs, but is not connected.
    DISCONNECTED = "disconnected"
    # analytics: an ML node is lost, or none has sent a heartbeat yet.
    LOST = "lost"
    # Could not be checked: what tells it (database, events worker) is down.
    UNKNOWN = "unknown"
    # Not part of this build yet (media server OQ-18, Face DB).
    NOT_CONFIGURED = "not_configured"


Overall = Literal["ok", "degraded", "down"]

_UNKNOWN = ComponentStatus.UNKNOWN
_NOT_CONFIGURED = ComponentStatus.NOT_CONFIGURED


@dataclass(frozen=True)
class Readiness:
    database: ComponentStatus
    events_worker: ComponentStatus = _UNKNOWN
    broker: ComponentStatus = _UNKNOWN
    timers_worker: ComponentStatus = _UNKNOWN
    analytics: ComponentStatus = _UNKNOWN
    media_server: ComponentStatus = _NOT_CONFIGURED
    face_db: ComponentStatus = _NOT_CONFIGURED

    @property
    def ready(self) -> bool:
        return self.database is ComponentStatus.OK

    @property
    def overall(self) -> Overall:
        if not self.ready:
            return "down"
        checked = [
            self.events_worker,
            self.broker,
            self.timers_worker,
            self.analytics,
            self.media_server,
            self.face_db,
        ]
        if all(s in (ComponentStatus.OK, _NOT_CONFIGURED) for s in checked):
            return "ok"
        return "degraded"


async def check_readiness(session: AsyncSession, *, now: datetime) -> Readiness:
    """Reads every component's state; never raises for a database outage."""
    try:
        async with asyncio.timeout(DATABASE_TIMEOUT):
            return await _read(session, now)
    except Exception as error:
        # A timeout is an OSError too: both mean unreachable.
        if not is_database_unavailable(error):
            raise
        logger.warning("health: database not reachable (%s)", describe(error))
        return Readiness(database=ComponentStatus.UNREACHABLE)


async def _read(session: AsyncSession, now: datetime) -> Readiness:
    try:
        versions = list(await session.scalars(_VERSION))
    except DBAPIError as error:
        if getattr(error.orig, "sqlstate", None) not in _NO_VERSION_SQLSTATES:
            raise
        return Readiness(database=ComponentStatus.WRONG_SCHEMA)
    if versions != [SCHEMA_REVISION]:
        # The tables below may not be what this code expects: not read.
        return Readiness(database=ComponentStatus.WRONG_SCHEMA)

    reports = {
        status.worker: status for status in await session.scalars(select(WorkerStatus))
    }
    events = reports.get(WorkerName.EVENTS)
    events_running = worker_running(events, now)
    if not events_running or events is None:
        broker = ComponentStatus.UNKNOWN
    elif events.broker_connected:
        broker = ComponentStatus.OK
    else:
        broker = ComponentStatus.DISCONNECTED

    state = await session.get(AnalyticsState, 1)
    if state is None:
        raise RuntimeError("analytics_state has no row: run the migrations")

    return Readiness(
        database=ComponentStatus.OK,
        events_worker=_worker(events_running),
        broker=broker,
        timers_worker=_worker(worker_running(reports.get(WorkerName.TIMERS), now)),
        analytics=ComponentStatus.OK
        if state.status is AnalyticsStatus.AVAILABLE
        else ComponentStatus.LOST,
    )


def worker_running(report: WorkerStatus | None, now: datetime) -> bool:
    """The one rule, for health and diagnostics: reported recently enough."""
    return report is not None and now - report.reported_at <= WORKER_SILENT_AFTER


def _worker(running: bool) -> ComponentStatus:
    return ComponentStatus.OK if running else ComponentStatus.DOWN
