"""The realtime WebSocket end to end: real app, real listener, real commits.

Sync tests: Starlette's TestClient runs the app (and its listener) in a
thread of its own; `client.portal` runs async database work inside it.
"""

import asyncio
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from typing import Any

import pytest
from anyio.from_thread import BlockingPortal
from fastapi import FastAPI
from sqlalchemy import text, update
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import create_async_engine
from starlette.testclient import TestClient, WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.api.v1 import realtime as realtime_api
from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings, get_settings
from app.db.models import Camera, Incident, User
from app.domain.camera import CameraSourceType
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.main import create_app
from app.realtime.hub import Client
from app.services.realtime import MessageType, announce

PASSWORD = "correct-horse-battery"
URL = "/api/v1/realtime"
NOW = datetime(2026, 12, 5, 9, 0, tzinfo=UTC)
# Enough pings to wait about 10 s at the test's heartbeat.
MAX_PINGS = 50


@pytest.fixture
def client(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> Iterator[TestClient]:
    # Short times, so tests do not wait 5 s or 30 s.
    monkeypatch.setattr(realtime_api, "AUTH_TIMEOUT", 0.5)
    monkeypatch.setattr(realtime_api, "HEARTBEAT_EVERY", 0.2)
    app = create_app()
    with TestClient(app) as client:
        portal(client).call(_until_listening, app)
        yield client
    asyncio.run(_empty_tables(migrated_db))


async def _until_listening(app: FastAPI) -> None:
    async with asyncio.timeout(10):
        await app.state.listener.connected.wait()


async def _empty_tables(settings: Settings) -> None:
    owner = create_async_engine(settings.migration_database_url)
    try:
        async with owner.begin() as connection:
            await connection.execute(
                text("TRUNCATE cameras, users, audit_entries CASCADE")
            )
    finally:
        await owner.dispose()


def portal(client: TestClient) -> BlockingPortal:
    """Runs async code in the app's thread; set while the client is open."""
    assert client.portal is not None
    return client.portal


def token_for(client: TestClient, role: Role) -> str:
    async def make() -> str:
        name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        async with client.app.state.session_factory() as session:  # type: ignore[attr-defined]
            session.add(
                User(login=name, password_hash=hash_password(PASSWORD), role=role)
            )
            await session.flush()
            new = await login(
                session,
                name,
                PASSWORD,
                policy=LoginPolicy.from_settings(get_settings()),
                now=datetime.now(UTC),
            )
            await session.commit()
            return new.token

    return portal(client).call(make)


def change(client: TestClient, message_type: MessageType) -> str:
    """Commits a new incident announced with this message; gives its id."""

    async def make() -> str:
        async with client.app.state.session_factory() as session:  # type: ignore[attr-defined]
            camera = Camera(
                code=f"cam-{uuid.uuid4().hex[:6]}",
                name="Camera",
                source_type=CameraSourceType.RTSP,
                source_ref="rtsp://media/cam",
            )
            session.add(camera)
            await session.flush()
            incident = Incident(
                incident_type=IncidentType.FIRE,
                severity=Severity.CRITICAL,
                status=IncidentStatus.NEW,
                camera_id=camera.id,
                occurred_at=NOW,
                created_received_at=NOW,
                model_version="test-model-1",
            )
            session.add(incident)
            await session.flush()
            await announce(session, message_type, incident)
            await session.commit()
            return str(incident.id)

    return portal(client).call(make)


@contextmanager
def logged_in(
    client: TestClient, role: Role
) -> Iterator[tuple[WebSocketTestSession, dict[str, Any]]]:
    """An open socket, logged in, and its ready message; closed after."""
    with client.websocket_connect(URL) as socket:
        socket.send_json({"type": "auth", "token": token_for(client, role)})
        yield socket, socket.receive_json()


def next_message(socket: WebSocketTestSession) -> dict[str, Any]:
    """The next message that is not a ping; pings are answered on the way."""
    for _ in range(MAX_PINGS):
        message: dict[str, Any] = socket.receive_json()
        if message.get("type") != "ping":
            return message
        socket.send_json({"type": "pong"})
    raise AssertionError("no message arrived")


def closed_with(socket: WebSocketTestSession, *, answer_pings: bool = True) -> int:
    """Reads until the server closes; gives the close code."""
    with pytest.raises(WebSocketDisconnect) as closed:  # noqa: PT012
        for _ in range(MAX_PINGS):
            message = socket.receive_json()
            if message.get("type") == "ping" and answer_pings:
                socket.send_json({"type": "pong"})
    return closed.value.code


# Logging in (§9.1)


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(None, id="nothing within the time"),
        pytest.param({"type": "hello"}, id="not an auth message"),
        pytest.param({"type": "auth", "token": "made-up"}, id="unknown token"),
        pytest.param({"type": "auth", "token": 42}, id="token not text"),
        pytest.param({"type": "auth"}, id="no token"),
    ],
)
def test_socket_needs_a_valid_token_first(
    client: TestClient, first: dict[str, Any] | None
) -> None:
    with client.websocket_connect(URL) as socket:
        if first is not None:
            socket.send_json(first)
        assert closed_with(socket) == 4401


def test_valid_token_in_a_message_of_another_type_is_refused(
    client: TestClient,
) -> None:
    # Only {"type": "auth"} logs in: a clear protocol, nothing guessed.
    token = token_for(client, Role.OPERATOR)
    with client.websocket_connect(URL) as socket:
        socket.send_json({"type": "subscribe", "token": token})
        assert closed_with(socket) == 4401


def test_token_in_the_url_is_not_accepted(client: TestClient) -> None:
    # URLs end up in logs: the token must come as the first message.
    token = token_for(client, Role.OPERATOR)
    with client.websocket_connect(f"{URL}?token={token}") as socket:
        assert closed_with(socket) == 4401


def test_ready_names_the_role_and_registers_the_client(client: TestClient) -> None:
    hub = client.app.state.hub  # type: ignore[attr-defined]
    with logged_in(client, Role.HEAD_OF_SECURITY) as (_, ready):
        assert ready == {
            "type": "ready",
            "schema_version": "1.0",
            "role": "HEAD_OF_SECURITY",
        }
        assert [c.role for c in hub.clients] == [Role.HEAD_OF_SECURITY]

    # Gone from the hub once it has left.
    for _ in range(50):
        if not hub.clients:
            break
        portal(client).call(asyncio.sleep, 0.05)
    assert hub.clients == frozenset()


# Messages


def test_committed_change_arrives(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):
        incident_id = change(client, MessageType.INCIDENT_CREATED)

        message = next_message(socket)
        assert message["type"] == "incident.created"
        assert message["sequence"] == 1
        assert message["payload"]["incident_id"] == incident_id
        assert message["payload"]["sound"] is True


def test_operator_does_not_get_escalations(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):
        change(client, MessageType.ESCALATION_RAISED)  # HOS only
        incident_id = change(client, MessageType.INCIDENT_UPDATED)

        # The first message it gets is the update: the escalation never came.
        message = next_message(socket)
        assert message["type"] == "incident.updated"
        assert message["payload"]["incident_id"] == incident_id
        assert message["sequence"] == 1


def test_administrator_gets_no_incident_message(client: TestClient) -> None:
    with logged_in(client, Role.ADMINISTRATOR) as (socket, _):
        change(client, MessageType.INCIDENT_CREATED)

        # Only pings for a while: nothing about the incident.
        for _ in range(5):
            assert socket.receive_json() == {"type": "ping"}
            socket.send_json({"type": "pong"})


# The heartbeat (§9.1, §14.1)


def test_client_that_does_not_answer_is_closed(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):
        assert closed_with(socket, answer_pings=False) == 4408


def test_answering_client_stays(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):
        for _ in range(5):
            assert socket.receive_json() == {"type": "ping"}
            socket.send_json({"type": "pong"})


def test_logout_ends_the_socket_at_once(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No heartbeat during the test: only the logout announcement can close it.
    monkeypatch.setattr(realtime_api, "HEARTBEAT_EVERY", 60)
    token = token_for(client, Role.OPERATOR)
    with client.websocket_connect(URL) as socket:
        socket.send_json({"type": "auth", "token": token})
        socket.receive_json()  # ready

        started = time.monotonic()
        client.post("/api/v1/auth/logout", headers={"Authorization": f"Bearer {token}"})

        assert closed_with(socket) == 4401
        # At once: not by the heartbeat a minute later.
        assert time.monotonic() - started < 5


def test_disabled_user_is_disconnected(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):

        async def disable() -> None:
            async with client.app.state.session_factory() as session:  # type: ignore[attr-defined]
                await session.execute(update(User).values(active=False))
                await session.commit()

        portal(client).call(disable)

        assert closed_with(socket) == 4401


def test_role_change_takes_effect(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):

        async def promote() -> None:
            async with client.app.state.session_factory() as session:  # type: ignore[attr-defined]
                await session.execute(update(User).values(role=Role.HEAD_OF_SECURITY))
                await session.commit()

        portal(client).call(promote)
        # After the next heartbeat the client counts as Head of Security.
        assert socket.receive_json() == {"type": "ping"}
        socket.send_json({"type": "pong"})
        assert socket.receive_json() == {"type": "ping"}
        socket.send_json({"type": "pong"})

        incident_id = change(client, MessageType.ESCALATION_RAISED)

        message = next_message(socket)
        assert message["type"] == "escalation.raised"
        assert message["payload"]["incident_id"] == incident_id


def test_client_messages_that_are_not_json_are_ignored(client: TestClient) -> None:
    with logged_in(client, Role.OPERATOR) as (socket, _):
        socket.send_text("not json")
        socket.send_bytes(b"\x00\x01")

        incident_id = change(client, MessageType.INCIDENT_CREATED)

        assert next_message(socket)["payload"]["incident_id"] == incident_id


def test_failure_inside_a_connection_closes_it_with_1011(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Logged and closed with a code, never lost as "exception never retrieved".
    async def broken(*_: Any) -> None:
        raise RuntimeError("a bug")

    monkeypatch.setattr(realtime_api, "_read", broken)
    token = token_for(client, Role.OPERATOR)
    with client.websocket_connect(URL) as socket:
        socket.send_json({"type": "auth", "token": token})
        # It may close even before "ready" is out: read whatever comes.
        assert closed_with(socket) == 1011


# The writer and the heartbeat alone: a slow browser or a database outage
# cannot be made through the test client.


class StuckSocket:
    """A socket whose sends never finish, or fail."""

    def __init__(self, *, fail: bool = False) -> None:
        self._fail = fail

    async def send_json(self, data: Any) -> None:
        if self._fail:
            raise RuntimeError("Cannot call send once a close message has been sent")
        await asyncio.sleep(3600)


def a_client() -> Client:
    return Client(user_id=uuid.uuid4(), role=Role.OPERATOR, session="hash")


async def test_too_slow_client_is_closed_not_left_behind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(realtime_api, "SEND_TIMEOUT", 0.05)
    client = a_client()
    client.push({"type": "ping"})

    async with asyncio.timeout(2):
        await realtime_api._write(StuckSocket(), client)  # type: ignore[arg-type]
    assert client.close_code == 4429


async def test_writer_stops_quietly_when_the_client_has_gone() -> None:
    client = a_client()
    client.push({"type": "ping"})

    async with asyncio.timeout(2):
        await realtime_api._write(StuckSocket(fail=True), client)  # type: ignore[arg-type]
    assert client.close_code is None


async def test_writer_stops_when_asked_to_close() -> None:
    client = a_client()
    client.close(4401)

    async with asyncio.timeout(2):
        await realtime_api._write(StuckSocket(), client)  # type: ignore[arg-type]


async def test_database_outage_skips_one_login_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A short outage must not disconnect every operator.
    monkeypatch.setattr(realtime_api, "HEARTBEAT_EVERY", 0.01)
    checks = 0

    async def flaky(*_: Any) -> tuple[uuid.UUID, Role]:
        nonlocal checks
        checks += 1
        if checks == 1:
            raise OperationalError("SELECT", {}, ConnectionResetError())
        return uuid.uuid4(), Role.HEAD_OF_SECURITY

    monkeypatch.setattr(realtime_api, "_user", flaky)
    client = a_client()
    pongs = realtime_api._Pongs()
    beating = asyncio.create_task(
        realtime_api._heartbeat(client, None, "token", pongs)  # type: ignore[arg-type]
    )
    try:
        async with asyncio.timeout(2):
            assert await client.outbox.get() == {"type": "ping"}  # check skipped
            pongs.unanswered = 0
            assert await client.outbox.get() == {"type": "ping"}  # checked
    finally:
        beating.cancel()
    assert client.close_code is None
    assert client.role is Role.HEAD_OF_SECURITY
