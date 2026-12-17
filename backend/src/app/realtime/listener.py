"""Listening for announced changes and handing them to the hub (SRS §9).

One asyncpg connection LISTENs on the realtime channel (SQLAlchemy has no
API for LISTEN). Messages arrive only for committed changes. After a lost
connection the listener reconnects; changes committed in the gap were not
heard, so every client is told to resync (refetch, §9.5).

It never stops on its own: an unexpected error is logged and it starts
again, since a dead listener would end every alarm on every screen.
"""

import asyncio
import contextlib
import json
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import asyncpg
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.errors import describe
from app.db.models import Notification
from app.domain.incident import Role
from app.realtime.hub import Hub
from app.services.realtime import CHANNEL, SESSION_REVOKED

logger = logging.getLogger(__name__)

FIRST_DELAY = 1.0
MAX_DELAY = 30.0
# A connection that died without a word (network) is noticed by a check
# this often, when nothing else arrives.
CHECK_EVERY = 30.0
# The longest a connect, the check or a close may take: without it a
# silently dead connection blocks until the TCP retry timeout (~15 minutes).
CHECK_TIMEOUT = 5.0


def listen_dsn(settings: Settings) -> str:
    """The app's database login, as asyncpg wants it (no SQLAlchemy driver)."""
    url = settings.database_url.set(drivername="postgresql")
    return url.render_as_string(hide_password=False)


class _Lost(Exception):
    """The listening connection was closed."""


class Listener:
    def __init__(
        self,
        hub: Hub,
        dsn: str,
        sessions: async_sessionmaker[AsyncSession],
        *,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
    ) -> None:
        self._hub = hub
        self._dsn = dsn
        self._sessions = sessions
        self._clock = clock
        # Set while LISTEN is active: messages announced before it are not
        # heard (tests wait for it; health could report it).
        self.connected = asyncio.Event()
        # How many times it has connected: a reconnect is seen even when it
        # is too quick to catch `connected` being cleared.
        self.connections = 0

    async def run(self) -> None:
        """Listens until cancelled, reconnecting after every failure."""
        delay = FIRST_DELAY
        while True:
            before = self.connections
            try:
                await self._listen()
            except _Lost:
                logger.warning("realtime listener connection closed, reconnecting")
            except (
                OSError,
                TimeoutError,
                asyncpg.PostgresError,
                asyncpg.InterfaceError,
            ) as error:
                logger.warning(
                    "realtime listener lost the database (%s)", describe(error)
                )
            except Exception:
                # A bug: logged with its traceback, and listening goes on.
                logger.exception("realtime listener failed, restarting")
            if self.connections > before:
                # It had been connected: a new problem, so start again quickly.
                delay = FIRST_DELAY
            await asyncio.sleep(delay)
            delay = min(delay * 2, MAX_DELAY)

    async def _listen(self) -> None:
        connection = await asyncpg.connect(self._dsn, timeout=CHECK_TIMEOUT)
        queue: asyncio.Queue[str] = asyncio.Queue()
        closed = asyncio.Event()
        try:
            await connection.add_listener(
                CHANNEL, lambda *args: queue.put_nowait(args[3])
            )
            connection.add_termination_listener(lambda *args: closed.set())
            logger.info("realtime listener connected")
            self.connections += 1
            self.connected.set()
            if self.connections > 1:
                # Changes committed while it was away were not heard.
                self._hub.resync(now=self._clock())
            while True:
                payload = await self._next(queue, closed, connection)
                await self.handle(payload)
        finally:
            self.connected.clear()
            with contextlib.suppress(Exception):
                await connection.close(timeout=CHECK_TIMEOUT)

    async def _next(
        self,
        queue: asyncio.Queue[str],
        closed: asyncio.Event,
        connection: Any,
    ) -> str:
        """The next message; raises _Lost as soon as the connection is gone."""
        while True:
            message = asyncio.ensure_future(queue.get())
            gone = asyncio.ensure_future(closed.wait())
            try:
                # Whichever comes first: waiting for messages alone would
                # notice a closed connection only after CHECK_EVERY.
                done, _ = await asyncio.wait(
                    {message, gone},
                    timeout=CHECK_EVERY,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (message, gone):
                    if not task.done():
                        task.cancel()
            if message in done:
                return message.result()
            if gone in done:
                raise _Lost
            # Quiet for a while: make sure the connection is still alive.
            await connection.execute("SELECT 1", timeout=CHECK_TIMEOUT)

    async def handle(self, payload: str) -> None:
        """Passes one announced message on, and logs who it reached."""
        try:
            announced = json.loads(payload)
            if not isinstance(announced, dict):
                raise ValueError("not an object")
        except ValueError:
            logger.warning("realtime message is not JSON, skipped")
            return
        if announced.get("type") == SESSION_REVOKED:
            if isinstance(announced.get("session"), str):
                self._hub.revoke(announced["session"])
            return
        now = self._clock()
        reached = self._hub.deliver(announced, now=now)
        await self._mark_delivered(announced, reached, now)

    async def _mark_delivered(
        self, announced: dict[str, Any], reached: set[Role], now: datetime
    ) -> None:
        ids = _notification_ids(announced, reached)
        if not ids:
            return
        try:
            async with self._sessions() as session:
                await session.execute(
                    update(Notification)
                    .where(
                        Notification.id.in_(ids), Notification.delivered_at.is_(None)
                    )
                    .values(delivered_at=now, version=Notification.version + 1)
                )
                await session.commit()
        except Exception as error:
            # The message is on its way; only the log entry is missing.
            logger.error("delivery not logged (%s)", describe(error))


def _notification_ids(announced: dict[str, Any], reached: set[Role]) -> list[uuid.UUID]:
    """The delivery-log rows of the roles the message reached."""
    by_role = announced.get("notifications")
    if not isinstance(by_role, dict):
        return []
    ids: list[uuid.UUID] = []
    for role in reached:
        value = by_role.get(role.value)
        try:
            ids.append(uuid.UUID(value))
        except (TypeError, ValueError, AttributeError):
            continue
    return ids
