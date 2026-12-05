"""The realtime WebSocket: alarms and incident changes as they happen (§9.1).

    connect  ws(s)://<host>/api/v1/realtime
    send     {"type": "auth", "token": "<session token>"}   within 5 s
    receive  {"type": "ready", ...}, then messages (§9.2) and pings
    answer   {"type": "pong"} to every {"type": "ping"}
    resync   {"type": "resync", ...}: messages may have been missed, refetch

The token is the first message, never in the URL: URLs end up in logs. A
cookie is not used either, so another site cannot open this socket in the
user's name (cross-site WebSocket hijacking).

Each connection has three tasks:
- the writer: the only one that sends, from the client's queue, in order;
- the reader: notes pongs, notices when the client leaves;
- the heartbeat: pings and checks the login again every 30 s.

Close codes: 4401 not logged in, or no longer (a logout closes at once; a
disabled account or an expired session at the next heartbeat); 4408 two
pings without an answer; 4429 the client cannot keep up; 1011 server error.
In every case the client reconnects and refetches.
"""

import asyncio
import contextlib
import logging
import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.sessions import authenticate, token_hash
from app.config import get_settings
from app.domain.incident import Role
from app.realtime.hub import (
    CLOSE_TOO_SLOW,
    CLOSE_UNAUTHENTICATED,
    SCHEMA_VERSION,
    Client,
    Hub,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# SRS §9.1 (proposed values).
AUTH_TIMEOUT = 5.0
HEARTBEAT_EVERY = 30.0
MISSED_PONGS_ALLOWED = 2
# The longest one message may take to send before the client counts as
# too slow (and is closed, never left behind).
SEND_TIMEOUT = 5.0

CLOSE_NO_ANSWER = 4408
CLOSE_SERVER_ERROR = 1011

Sessions = async_sessionmaker[AsyncSession]


@router.websocket("/realtime")
async def realtime(websocket: WebSocket) -> None:
    await websocket.accept()
    hub: Hub = websocket.app.state.hub
    sessions: Sessions = websocket.app.state.session_factory

    token = await _first_auth(websocket)
    found = await _user(sessions, token) if token is not None else None
    if token is None or found is None:
        await _close(websocket, CLOSE_UNAUTHENTICATED)
        return
    user_id, role = found

    key = get_settings().session_signing_key.get_secret_value()
    client = Client(user_id=user_id, role=role, session=token_hash(token, key))
    client.push({"type": "ready", "schema_version": SCHEMA_VERSION, "role": role.value})
    hub.add(client)
    pongs = _Pongs()
    writing = asyncio.create_task(_write(websocket, client))
    reading = asyncio.create_task(_read(websocket, pongs))
    beating = asyncio.create_task(_heartbeat(client, sessions, token, pongs))
    try:
        # The writer ends when the socket must close (or a send failed); the
        # reader when the client left. The heartbeat only asks to close.
        done, _ = await asyncio.wait(
            {writing, reading}, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        hub.remove(client)
        # Cancelled, not awaited: the handler ends at once once the client
        # has left (a server that is stopping cancels handlers still busy).
        for task in (writing, reading, beating):
            task.cancel()
    # A finished task's error is read here, never lost as "never retrieved".
    # (The heartbeat catches and logs its own.)
    for task in done:
        error = task.exception()
        if error is not None:
            logger.error("realtime connection failed", exc_info=error)
            client.close(CLOSE_SERVER_ERROR)
    if client.close_code is not None:
        await _close(websocket, client.close_code)


async def _close(websocket: WebSocket, code: int) -> None:
    # The client may have gone already: nothing left to close then.
    with contextlib.suppress(Exception):
        await websocket.close(code)


async def _first_auth(websocket: WebSocket) -> str | None:
    """The token of the first message, if it is an auth message in time."""
    try:
        message = await asyncio.wait_for(websocket.receive_json(), AUTH_TIMEOUT)
    # KeyError: binary data instead of text.
    except (TimeoutError, ValueError, KeyError, WebSocketDisconnect):
        return None
    if (
        isinstance(message, dict)
        and message.get("type") == "auth"
        and isinstance(message.get("token"), str)
    ):
        token: str = message["token"]
        return token
    return None


async def _user(sessions: Sessions, token: str) -> tuple[uuid.UUID, Role] | None:
    """The user of a valid session, read fresh, as for every REST request."""
    settings = get_settings()
    async with sessions() as session:
        user = await authenticate(
            session,
            token,
            key=settings.session_signing_key.get_secret_value(),
            now=datetime.now(UTC),
        )
        return (user.id, user.role) if user is not None else None


async def _write(websocket: WebSocket, client: Client) -> None:
    """Sends the client's queue, in order, until it must close."""
    while True:
        message = asyncio.ensure_future(client.outbox.get())
        closing = asyncio.ensure_future(client.closing.wait())
        try:
            done, _ = await asyncio.wait(
                {message, closing}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for task in (message, closing):
                if not task.done():
                    task.cancel()
        if closing in done:
            return
        try:
            await asyncio.wait_for(websocket.send_json(message.result()), SEND_TIMEOUT)
        except TimeoutError:
            client.close(CLOSE_TOO_SLOW)
            return
        except (WebSocketDisconnect, RuntimeError, OSError):
            return  # the client has gone


class _Pongs:
    """Pings sent since the last pong."""

    def __init__(self) -> None:
        self.unanswered = 0


async def _read(websocket: WebSocket, pongs: _Pongs) -> None:
    """Reads what the client sends: only pongs matter; until it leaves."""
    while True:
        try:
            message = await websocket.receive_json()
        except WebSocketDisconnect:
            return
        except (ValueError, KeyError):
            continue  # not JSON, or binary data: ignored
        if isinstance(message, dict) and message.get("type") == "pong":
            pongs.unanswered = 0


async def _heartbeat(
    client: Client, sessions: Sessions, token: str, pongs: _Pongs
) -> None:
    """Every HEARTBEAT_EVERY: checks the client answers and is still allowed.

    The token is checked again, so a disabled account or an expired session
    ends the connection too, and a role change takes effect (§14.1). It
    never sends itself: the ping goes through the queue like any message.
    """
    try:
        while True:
            await asyncio.sleep(HEARTBEAT_EVERY)
            if pongs.unanswered >= MISSED_PONGS_ALLOWED:
                client.close(CLOSE_NO_ANSWER)
                return
            try:
                found = await _user(sessions, token)
            except (OSError, SQLAlchemyError) as error:
                # A short database outage must not drop every operator:
                # this check is skipped, the next one counts.
                logger.warning(
                    "realtime login check skipped (%s)", type(error).__name__
                )
            else:
                if found is None:
                    client.close(CLOSE_UNAUTHENTICATED)
                    return
                client.role = found[1]
            pongs.unanswered += 1
            client.push({"type": "ping"})
    except Exception:
        logger.exception("realtime heartbeat failed")
        client.close(CLOSE_SERVER_ERROR)
