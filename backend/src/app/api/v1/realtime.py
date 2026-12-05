"""The realtime WebSocket: alarms and incident changes as they happen (§9.1).

    connect  ws(s)://<host>/api/v1/realtime
    send     {"type": "auth", "token": "<session token>"}   within 5 s
    receive  {"type": "ready", ...}, then messages (§9.2) and pings
    answer   {"type": "pong"} to every {"type": "ping"}

The token is the first message, never in the URL: URLs end up in logs. A
cookie is not used either, so another site cannot open this socket in the
user's name (cross-site WebSocket hijacking).

Close codes: 4401 not logged in (or no longer: logout, disabled account,
expired session); 4408 two pings without an answer.
"""

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.auth.sessions import authenticate
from app.config import get_settings
from app.domain.incident import Role
from app.realtime.hub import SCHEMA_VERSION, Client, Hub

logger = logging.getLogger(__name__)

router = APIRouter()

# SRS §9.1 (proposed values).
AUTH_TIMEOUT = 5.0
HEARTBEAT_EVERY = 30.0
MISSED_PONGS_ALLOWED = 2

CLOSE_UNAUTHENTICATED = 4401
CLOSE_NO_ANSWER = 4408


class _Sender:
    """One message at a time on a socket: the hub (other alarms) and the
    heartbeat send from different tasks."""

    def __init__(self, websocket: WebSocket) -> None:
        self._websocket = websocket
        self._lock = asyncio.Lock()

    async def send_json(self, data: Any) -> None:
        async with self._lock:
            await self._websocket.send_json(data)


@router.websocket("/realtime")
async def realtime(websocket: WebSocket) -> None:
    await websocket.accept()
    hub: Hub = websocket.app.state.hub
    sessions: async_sessionmaker[AsyncSession] = websocket.app.state.session_factory

    token = await _first_auth(websocket)
    found = await _user(sessions, token) if token is not None else None
    if token is None or found is None:
        await websocket.close(CLOSE_UNAUTHENTICATED)
        return
    user_id, role = found

    sender = _Sender(websocket)
    client = Client(sender=sender, user_id=user_id, role=role)
    await sender.send_json(
        {"type": "ready", "schema_version": SCHEMA_VERSION, "role": role.value}
    )
    hub.add(client)
    pongs = _Pongs()
    try:
        receiving = asyncio.create_task(_receive(websocket, pongs))
        beating = asyncio.create_task(
            _heartbeat(websocket, sender, client, sessions, token, pongs)
        )
        # Whichever ends first (the client left, or the heartbeat closed the
        # socket) ends the other.
        _, pending = await asyncio.wait(
            {receiving, beating}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
    finally:
        hub.remove(client)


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


async def _user(
    sessions: async_sessionmaker[AsyncSession], token: str
) -> tuple[uuid.UUID, Role] | None:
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


class _Pongs:
    """Pings sent since the last pong."""

    def __init__(self) -> None:
        self.unanswered = 0


async def _receive(websocket: WebSocket, pongs: _Pongs) -> None:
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
    websocket: WebSocket,
    sender: _Sender,
    client: Client,
    sessions: async_sessionmaker[AsyncSession],
    token: str,
    pongs: _Pongs,
) -> None:
    """Every HEARTBEAT_EVERY: checks the client answers and is still allowed.

    The token is checked again, so a logout, a disabled account or an expired
    session ends the connection too, and a role change takes effect (§14.1).
    """
    while True:
        await asyncio.sleep(HEARTBEAT_EVERY)
        if pongs.unanswered >= MISSED_PONGS_ALLOWED:
            await websocket.close(CLOSE_NO_ANSWER)
            return
        found = await _user(sessions, token)
        if found is None:
            await websocket.close(CLOSE_UNAUTHENTICATED)
            return
        client.role = found[1]
        pongs.unanswered += 1
        await sender.send_json({"type": "ping"})
