"""Timer worker: fires due timers every second (SRS §6.5).

On the same tick it marks ML nodes lost whose heartbeat stopped (SRS §15 F1),
and every few seconds it reports that it runs, for the health check. Once a
minute it expires consents past their end, so their persons can no longer
be searched (BE-FR-65). Every tick it also deletes face messages whose event
never came: they hold biometric data, kept only for their grace period.
Every few minutes it deletes rows past their retention period (OQ-17).
Beside that loop, in its own task, it runs the due identification searches
(SRS §11.2): a slow Face DB (up to 2 s a search) never delays a timer
(BE-FR-34).

Run: python -m app.workers.timers

One instance is enough. More are safe (SKIP LOCKED: no timer fires twice) but
not faster: each reads the same due timers.
"""

import asyncio
import logging
import signal
import time
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.errors import describe, is_database_unavailable
from app.db.session import (
    build_engine,
    create_session_factory,
    wait_for_database,
)
from app.domain.worker import WorkerName
from app.services.analytics import mark_silent_nodes_lost
from app.services.face_db import expire_consents
from app.services.identification import drop_expired_holds
from app.services.identification_search import (
    FaceDbHealth,
    SearchRules,
    search_due_identifications,
)
from app.services.retention import RetentionRules, delete_expired_rows
from app.services.timers import EscalationRepeat, fire_due_timers
from app.services.worker_status import REPORT_EVERY, save_worker_status

logger = logging.getLogger(__name__)


TICK = 1.0  # seconds (SRS §6.5)
MAX_DELAY = 30.0
# Seconds between expiry sweeps; with a backlog, every tick until it is
# cleared. A consent can still look valid for up to this long, so the
# identification search must also filter on its end date, not only on
# search_enabled.
CONSENT_SWEEP_EVERY = 60.0
# Seconds between retention sweeps. Periods are days long: a few minutes
# late changes nothing.
RETENTION_SWEEP_EVERY = 600.0
# With a backlog, the next batch comes this soon: not on every tick, so the
# incident timers keep their second (SRS §6.5).
RETENTION_BACKLOG_PAUSE = 5.0


async def check_heartbeats(
    sessions: async_sessionmaker[AsyncSession], silence: timedelta
) -> list[str]:
    """Marks silent ML nodes lost, in one transaction; returns their ids."""
    async with sessions() as session:
        lost = await mark_silent_nodes_lost(
            session, now=datetime.now(UTC), silence=silence
        )
        await session.commit()
    for node_id in lost:
        logger.warning(
            "analytics node %s lost: no heartbeat for %.0fs",
            node_id,
            silence.total_seconds(),
        )
    return lost


async def sweep_consents(sessions: async_sessionmaker[AsyncSession]) -> bool:
    """Expires one batch of consents past their end, in one transaction.

    Returns whether more may be due. A bug here is logged, not raised: it
    must not stop the incident timers. An unreachable database is raised,
    for the loop's usual wait.
    """
    try:
        async with sessions() as session:
            result = await expire_consents(session, now=datetime.now(UTC))
            await session.commit()
    except Exception as error:
        if is_database_unavailable(error):
            raise
        logger.exception("consent expiry sweep failed")
        return False
    if result.expired:
        logger.info("expired %d consents", result.expired)
    return result.more


async def drop_face_holds(sessions: async_sessionmaker[AsyncSession]) -> int:
    """Deletes held face messages past their grace period; returns how many.

    Like the consent sweep: a bug is logged, not raised, and an unreachable
    database is raised for the loop's usual wait.
    """
    try:
        async with sessions() as session:
            dropped = await drop_expired_holds(session, now=datetime.now(UTC))
            await session.commit()
    except Exception as error:
        if is_database_unavailable(error):
            raise
        logger.exception("face message cleanup failed")
        return 0
    if dropped:
        # Their event was rejected or lost: no participant to attach to.
        logger.warning("dropped %d face messages whose event never came", dropped)
    return dropped


async def sweep_retention(
    sessions: async_sessionmaker[AsyncSession], rules: RetentionRules
) -> bool:
    """Deletes one batch of rows past their retention period, in one
    transaction. Returns whether more may be due.

    Like the consent sweep: a bug is logged, not raised, and an unreachable
    database is raised for the loop's usual wait.
    """
    try:
        async with sessions() as session:
            result = await delete_expired_rows(session, rules, now=datetime.now(UTC))
            await session.commit()
    except Exception as error:
        if is_database_unavailable(error):
            raise
        logger.exception("retention sweep failed")
        return False
    if result.total:
        counts = ", ".join(
            f"{table}={count}" for table, count in result.deleted.items() if count
        )
        logger.info("retention: deleted %s", counts)
    return result.more


async def run_searches(
    sessions: async_sessionmaker[AsyncSession],
    rules: SearchRules,
    face_db: FaceDbHealth | None = None,
) -> None:
    """Runs the due identification searches every tick, until cancelled.

    Its own loop, with its own wait while the database is down. A bug
    outside a single search is raised: run() then stops the worker.
    """
    # Searches that failed with a bug in this process; see
    # search_due_identifications.
    broken: set[uuid.UUID] = set()
    delay = TICK
    while True:
        try:
            searched = await search_due_identifications(
                sessions, rules, datetime.now(UTC), broken=broken, face_db=face_db
            )
        except Exception as error:
            if not is_database_unavailable(error):
                raise
            logger.warning(
                "identification search: database not reachable (%s), retry in %.0fs",
                describe(error),
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_DELAY)
            continue
        if searched:
            logger.info("ran %d identification searches", searched)
        delay = TICK
        await asyncio.sleep(TICK)


async def report_running(
    sessions: async_sessionmaker[AsyncSession],
    started_at: datetime,
    face_db: FaceDbHealth | None = None,
) -> None:
    async with sessions() as session:
        await save_worker_status(
            session,
            WorkerName.TIMERS,
            started_at=started_at,
            now=datetime.now(UTC),
            face_db_available=face_db.available if face_db else None,
        )
        await session.commit()


async def run(settings: Settings) -> None:
    started_at = datetime.now(UTC)
    engine = build_engine(settings)
    try:
        await wait_for_database(engine, first_delay=TICK, max_delay=MAX_DELAY)
        sessions = create_session_factory(engine)
        heartbeat_timeout = timedelta(seconds=settings.ml_heartbeat_timeout_seconds)
        # Written by the searches, read by the reports (one process).
        face_db = FaceDbHealth()
        searches = asyncio.create_task(
            run_searches(sessions, SearchRules.from_settings(settings), face_db)
        )
        try:
            await _run_timers(
                sessions,
                heartbeat_timeout,
                started_at,
                searches,
                face_db,
                RetentionRules.from_settings(settings),
                EscalationRepeat.from_settings(settings),
            )
        finally:
            searches.cancel()
            await asyncio.gather(searches, return_exceptions=True)
    finally:
        await engine.dispose()


async def _run_timers(
    sessions: async_sessionmaker[AsyncSession],
    heartbeat_timeout: timedelta,
    started_at: datetime,
    searches: "asyncio.Task[None]",
    face_db: FaceDbHealth,
    retention: RetentionRules,
    repeat: EscalationRepeat,
) -> None:
    # Timers that failed in this process; tried again after a restart.
    broken: set[uuid.UUID] = set()
    delay = TICK
    # Monotonic: a clock set back must not stop the reports.
    next_report = time.monotonic()
    next_sweep = time.monotonic()
    next_retention = time.monotonic()
    while True:
        if searches.done():
            # The searches stopped on a bug: so does the worker, loudly.
            searches.result()
            raise RuntimeError("identification searches stopped")
        try:
            fired = await fire_due_timers(
                sessions, datetime.now(UTC), broken=broken, repeat=repeat
            )
            await check_heartbeats(sessions, heartbeat_timeout)
            await drop_face_holds(sessions)
            if time.monotonic() >= next_sweep:
                more = await sweep_consents(sessions)
                next_sweep = time.monotonic() + (0 if more else CONSENT_SWEEP_EVERY)
            if time.monotonic() >= next_retention:
                more = await sweep_retention(sessions, retention)
                next_retention = time.monotonic() + (
                    RETENTION_BACKLOG_PAUSE if more else RETENTION_SWEEP_EVERY
                )
            # After the work: a worker that keeps failing on it does not
            # report itself running.
            if time.monotonic() >= next_report:
                await report_running(sessions, started_at, face_db)
                next_report = time.monotonic() + REPORT_EVERY
        except Exception as error:
            # Errors of single timers are handled inside; anything else
            # (in the heartbeat check too) is a bug and stops the worker
            # loudly.
            if not is_database_unavailable(error):
                raise
            logger.warning(
                "database not reachable (%s), retry in %.0fs",
                describe(error),
                delay,
            )
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_DELAY)
            continue
        if fired:
            logger.info("fired %d timers", fired)
        delay = TICK
        await asyncio.sleep(TICK)


async def _main() -> None:
    task = asyncio.current_task()
    if task is not None:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    await run(get_settings())


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    try:
        asyncio.run(_main())
    except (KeyboardInterrupt, asyncio.CancelledError):
        logger.info("timer worker stopped")


if __name__ == "__main__":
    main()
