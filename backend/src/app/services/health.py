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
    # No answer. Media server, clip storage, Face DB: as the worker that
    # uses it sees it (a refused login too).
    UNREACHABLE = "unreachable"
    # database: not at the version this code needs.
    WRONG_SCHEMA = "wrong_schema"
    # a worker: no report for WORKER_SILENT_AFTER.
    DOWN = "down"
    # broker: the events worker runs, but is not connected.
    DISCONNECTED = "disconnected"
    # analytics: an ML node is lost, or none has sent a heartbeat yet.
    LOST = "lost"
    # Could not be checked: what tells it (database, a worker) is down.
    UNKNOWN = "unknown"


Overall = Literal["ok", "degraded", "down"]

_UNKNOWN = ComponentStatus.UNKNOWN


@dataclass(frozen=True)
class Readiness:
    database: ComponentStatus
    events_worker: ComponentStatus = _UNKNOWN
    broker: ComponentStatus = _UNKNOWN
    timers_worker: ComponentStatus = _UNKNOWN
    analytics: ComponentStatus = _UNKNOWN
    archive_worker: ComponentStatus = _UNKNOWN
    # Told by the archive worker.
    media_server: ComponentStatus = _UNKNOWN
    clip_storage: ComponentStatus = _UNKNOWN
    # Told by the timers worker, from its searches.
    face_db: ComponentStatus = _UNKNOWN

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
            self.archive_worker,
            self.media_server,
            self.clip_storage,
            self.face_db,
        ]
        if all(status is ComponentStatus.OK for status in checked):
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

    timers = reports.get(WorkerName.TIMERS)
    timers_running = worker_running(timers, now)
    archive = reports.get(WorkerName.ARCHIVE)
    archive_running = worker_running(archive, now)

    state = await session.get(AnalyticsState, 1)
    if state is None:
        raise RuntimeError("analytics_state has no row: run the migrations")

    return Readiness(
        database=ComponentStatus.OK,
        events_worker=_worker(events_running),
        broker=broker,
        timers_worker=_worker(timers_running),
        analytics=ComponentStatus.OK
        if state.status is AnalyticsStatus.AVAILABLE
        else ComponentStatus.LOST,
        archive_worker=_worker(archive_running),
        media_server=_reached(
            archive.media_server_reachable if archive and archive_running else None
        ),
        clip_storage=_reached(
            archive.clip_storage_reachable if archive and archive_running else None
        ),
        # Not searched yet: nothing says it is down.
        face_db=_reached(
            (timers.face_db_available is not False)
            if timers and timers_running
            else None
        ),
    )


def worker_running(report: WorkerStatus | None, now: datetime) -> bool:
    """The one rule, for health and diagnostics: reported recently enough."""
    return report is not None and now - report.reported_at <= WORKER_SILENT_AFTER


def _reached(reachable: bool | None) -> ComponentStatus:
    # None: the worker that checks it is down, so nobody knows.
    if reachable is None:
        return ComponentStatus.UNKNOWN
    return ComponentStatus.OK if reachable else ComponentStatus.UNREACHABLE


def _worker(running: bool) -> ComponentStatus:
    return ComponentStatus.OK if running else ComponentStatus.DOWN
