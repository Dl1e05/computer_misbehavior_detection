"""Archive worker: copies the clips of confirmed incidents (SRS §13.4, §13.5).

Every tick it copies the due clips from the media server's recording into
the clip storage (services.archive). Every few seconds it reports that it
runs, and whether the media server and the clip storage answer, for the
health check (§18.6).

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
from datetime import UTC, datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.media import MediaServer
from app.archive.storage import ClipStorage
from app.config import Settings, get_settings
from app.db.errors import describe, is_database_unavailable
from app.db.session import build_engine, create_session_factory, wait_for_database
from app.domain.worker import WorkerName
from app.services.archive import copy_due_clips
from app.services.worker_status import REPORT_EVERY, save_worker_status

logger = logging.getLogger(__name__)

TICK = 1.0  # seconds
MAX_DELAY = 30.0


async def report_running(
    sessions: async_sessionmaker[AsyncSession],
    started_at: datetime,
    media: MediaServer,
    storage: ClipStorage,
) -> None:
    # Asked first: a slow answer must not hold the database row.
    media_ok = await media.reachable()
    storage_ok = await storage.reachable()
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


async def run(settings: Settings) -> None:
    started_at = datetime.now(UTC)
    engine = build_engine(settings)
    media = MediaServer.from_settings(settings)
    storage = ClipStorage.from_settings(settings)
    try:
        await wait_for_database(engine, first_delay=TICK, max_delay=MAX_DELAY)
        sessions = create_session_factory(engine)
        # Clips that failed with a bug in this process; tried again after a
        # restart.
        broken: set[uuid.UUID] = set()
        delay = TICK
        # Monotonic: a clock set back must not stop the reports.
        next_report = time.monotonic()
        while True:
            try:
                copied = await copy_due_clips(
                    sessions, media, storage, datetime.now(UTC), broken=broken
                )
                if time.monotonic() >= next_report:
                    await report_running(sessions, started_at, media, storage)
                    next_report = time.monotonic() + REPORT_EVERY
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
        await media.aclose()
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
