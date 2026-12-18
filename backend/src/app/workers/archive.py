"""Archive worker: copies the clips of confirmed incidents (SRS §13.4, §13.5).

Every tick it copies the due clips from the media server's recording into
the clip storage (services.archive). Every few minutes it deletes clips
past their retention period (services.clip_retention). Every minute it
brings the media server's camera paths in step with the cameras
(services.media_sync). Apart from that, in
its own task, it
reports every few seconds that it runs and whether the media server and
the clip storage answer, for the health check (§18.6): a batch of slow
copies must not make it look down. Every call out has a time-out, so the
copying cannot hang while the reports go on.

Its own process: an archive that is slow or down never holds up an alarm
or a timer (BE-FR-34).

Run: python -m app.workers.archive

More than one instance is safe (SKIP LOCKED: no clip is copied twice at
once) but one is enough for the demo.
"""

import asyncio
import logging
import signal
import time
import uuid
from collections.abc import Awaitable, Set
from datetime import UTC, datetime, timedelta

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.media import MediaServer, MediaServerError
from app.archive.storage import ClipStorage
from app.config import Settings, get_settings
from app.db.errors import describe, is_database_unavailable
from app.db.session import build_engine, create_session_factory, wait_for_database
from app.domain.worker import WorkerName
from app.services.archive import copy_due_clips
from app.services.clip_retention import delete_expired_clips
from app.services.media_sync import SyncResult, sync_cameras
from app.services.worker_status import REPORT_EVERY, save_worker_status

logger = logging.getLogger(__name__)

TICK = 1.0  # seconds
MAX_DELAY = 30.0
# Well under the 15 s after which a silent worker counts as down.
CHECK_TIMEOUT = 3.0
# Seconds between clip retention sweeps. Periods are days long: a few
# minutes late changes nothing.
RETENTION_SWEEP_EVERY = 600.0
# With a backlog, the next batch comes this soon: not on every tick, so the
# copying keeps most of the worker's time.
RETENTION_BACKLOG_PAUSE = 5.0
# Seconds between camera path syncs: how long a media server restart, or a
# change the API could not pass on, leaves a camera unrecorded at most.
MEDIA_SYNC_EVERY = 60.0
# The most one camera path sync may take (checked between cameras): the
# rest waits for the next one rather than the clips.
MEDIA_SYNC_BUDGET = 30.0


async def report_running(
    sessions: async_sessionmaker[AsyncSession],
    started_at: datetime,
    media: MediaServer,
    storage: ClipStorage,
) -> None:
    # Asked first and together: a slow answer must not hold the database
    # row, or delay the report past the health check's patience.
    media_ok, storage_ok = await asyncio.gather(
        _answers(media.reachable()), _answers(storage.reachable())
    )
    async with sessions() as session:
        await save_worker_status(
            session,
            WorkerName.ARCHIVE,
            started_at=started_at,
            now=datetime.now(UTC),
            media_server_reachable=media_ok,
            clip_storage_reachable=storage_ok,
        )
        await session.commit()


async def _answers(check: Awaitable[bool]) -> bool:
    try:
        return await asyncio.wait_for(check, CHECK_TIMEOUT)
    except TimeoutError:
        return False


async def sweep_clips(
    sessions: async_sessionmaker[AsyncSession],
    storage: ClipStorage,
    period: timedelta,
    broken: set[uuid.UUID] | None = None,
) -> bool:
    """Deletes one batch of clips past their retention period; returns
    whether more may be due.

    A bug here is logged, not raised: it must not stop the copying. An
    unreachable database is raised, for the loop's usual wait.
    """
    try:
        sweep = await delete_expired_clips(
            sessions, storage, datetime.now(UTC), period=period, broken=broken
        )
    except Exception as error:
        if is_database_unavailable(error):
            raise
        logger.exception("clip retention sweep failed")
        return False
    if sweep.deleted:
        logger.info("retention: deleted %d clips", sweep.deleted)
    return sweep.more


async def sync_media_paths(
    sessions: async_sessionmaker[AsyncSession],
    media: MediaServer,
    *,
    force_logins: bool | Set[uuid.UUID] = False,
) -> SyncResult | None:
    """One camera path sync, within MEDIA_SYNC_BUDGET; its result, or None
    if it did not run. A media server that does not answer, or a bug, is
    logged: it must not stop the copying. An unreachable database is
    raised, for the loop's usual wait."""
    try:
        async with sessions() as session:
            result = await sync_cameras(
                session, media, force_logins=force_logins, budget=MEDIA_SYNC_BUDGET
            )
    except MediaServerError as error:
        logger.warning("camera paths not synced: %s", error)
        return None
    except Exception as error:
        if is_database_unavailable(error):
            raise
        logger.exception("camera path sync failed")
        return None
    if result.changed or result.failed:
        logger.info(
            "camera paths: %d added, %d updated, %d removed, %d failed",
            result.added,
            result.replaced,
            result.deleted,
            result.failed,
        )
    return result


async def keep_reporting(
    sessions: async_sessionmaker[AsyncSession],
    started_at: datetime,
    media: MediaServer,
    storage: ClipStorage,
) -> None:
    """Reports every REPORT_EVERY until cancelled. A database outage only
    skips a report (the copying loop waits it out); a bug ends the task,
    and the loop raises it."""
    while True:
        try:
            await report_running(sessions, started_at, media, storage)
        except Exception as error:
            if not is_database_unavailable(error):
                raise
            logger.warning("report not saved (%s)", describe(error))
        await asyncio.sleep(REPORT_EVERY)


async def run(settings: Settings) -> None:
    started_at = datetime.now(UTC)
    engine = build_engine(settings)
    media = MediaServer.from_settings(settings)
    storage = ClipStorage.from_settings(settings)
    reporting: asyncio.Task[None] | None = None
    try:
        await wait_for_database(engine, first_delay=TICK, max_delay=MAX_DELAY)
        sessions = create_session_factory(engine)
        reporting = asyncio.create_task(
            keep_reporting(sessions, started_at, media, storage)
        )
        # Clips that failed with a bug in this process; tried again after a
        # restart.
        broken: set[uuid.UUID] = set()
        # The same for clips whose deletion failed with a bug.
        not_deleted: set[uuid.UUID] = set()
        retention = timedelta(days=settings.retention_clips_days)
        # Monotonic: a clock set back must not stop the sweeps.
        next_retention = time.monotonic()
        next_media_sync = time.monotonic()
        # Logins may be new since the last run (media_sync): every camera is
        # forced (None) until a sync gets through, then only those it left
        # unfinished, until each was written once.
        logins_pending: set[uuid.UUID] | None = None
        delay = TICK
        while True:
            if reporting.done():
                # It only ends with a bug: raised here, stopping the worker.
                reporting.result()
            try:
                copied = await copy_due_clips(
                    sessions,
                    media,
                    storage,
                    datetime.now(UTC),
                    broken=broken,
                    clock=lambda: datetime.now(UTC),
                )
                if time.monotonic() >= next_retention:
                    more = await sweep_clips(sessions, storage, retention, not_deleted)
                    next_retention = time.monotonic() + (
                        RETENTION_BACKLOG_PAUSE if more else RETENTION_SWEEP_EVERY
                    )
                if time.monotonic() >= next_media_sync:
                    synced = await sync_media_paths(
                        sessions,
                        media,
                        force_logins=True if logins_pending is None else logins_pending,
                    )
                    if synced is not None:
                        logins_pending = (
                            synced.unfinished
                            if logins_pending is None
                            else logins_pending & synced.unfinished
                        )
                    next_media_sync = time.monotonic() + MEDIA_SYNC_EVERY
            except Exception as error:
                # Errors of single clips are handled inside; anything else is
                # a bug and stops the worker loudly.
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
            if copied:
                logger.info("tried %d clips", copied)
            delay = TICK
            await asyncio.sleep(TICK)
    finally:
        if reporting is not None:
            reporting.cancel()
            await asyncio.gather(reporting, return_exceptions=True)
        await media.aclose()
        storage.close()
        await engine.dispose()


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
        logger.info("archive worker stopped")


if __name__ == "__main__":
    main()
