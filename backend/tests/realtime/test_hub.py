"""The hub: who gets which message, and what it looks like (SRS §9).

The hub only queues; each connection's writer sends (tested end to end in
test_websocket.py). So here every check reads the clients' queues.
"""

import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from app.domain.incident import Role
from app.realtime import hub as hub_module
from app.realtime.hub import PAYLOAD_FIELDS, Client, Hub

NOW = datetime(2026, 12, 5, 9, 0, 0, 123000, tzinfo=UTC)


def announced(message_type: str = "incident.created", **changes: Any) -> dict[str, Any]:
    """What announce() sends, with the delivery-log ids of every role."""
    return {
        "type": message_type,
        "message_id": str(uuid.uuid4()),
        "incident_id": str(uuid.uuid4()),
        "version": 1,
        "status": "NEW",
        "incident_type": "fire",
        "severity": "CRITICAL",
        "camera_id": str(uuid.uuid4()),
        "sound": message_type == "incident.created",
        "notifications": {"OPERATOR": "id-1", "HEAD_OF_SECURITY": "id-2"},
    } | changes


def connect(hub: Hub, role: Role, session: str = "") -> Client:
    client = Client(
        user_id=uuid.uuid4(), role=role, session=session or uuid.uuid4().hex
    )
    hub.add(client)
    return client


def queued(client: Client) -> list[dict[str, Any]]:
    """Everything waiting in the client's queue (and empties it)."""
    messages = []
    while not client.outbox.empty():
        messages.append(client.outbox.get_nowait())
    return messages


@pytest.fixture
def hub() -> Hub:
    return Hub()


# Who gets it (§9.4)


@pytest.mark.parametrize(
    ("message_type", "receivers"),
    [
        ("incident.created", {Role.OPERATOR, Role.HEAD_OF_SECURITY}),
        ("suspicion.created", {Role.OPERATOR, Role.HEAD_OF_SECURITY}),
        ("incident.updated", {Role.OPERATOR, Role.HEAD_OF_SECURITY}),
        ("escalation.raised", {Role.HEAD_OF_SECURITY}),
    ],
)
def test_each_role_gets_only_what_it_may_see(
    hub: Hub, message_type: str, receivers: set[Role]
) -> None:
    clients = {role: connect(hub, role) for role in Role}

    reached = hub.deliver(announced(message_type), now=NOW)

    assert reached == receivers
    got = {role for role, client in clients.items() if queued(client)}
    assert got == receivers
    # Never anything about incidents for the Administrator.
    assert queued(clients[Role.ADMINISTRATOR]) == []


# What it looks like (§9.2)


def test_message_is_built_from_an_allow_list(hub: Hub) -> None:
    # The announced payload also holds every role's delivery-log ids: an
    # operator must not see the Head of Security's.
    client = connect(hub, Role.OPERATOR)
    message = announced(secret="must not travel")

    hub.deliver(message, now=NOW)

    (envelope,) = queued(client)
    assert set(envelope) == {
        "type",
        "schema_version",
        "sequence",
        "server_time",
        "payload",
    }
    assert envelope["type"] == "incident.created"
    assert envelope["schema_version"] == "1.0"
    assert envelope["server_time"] == "2026-12-05T09:00:00.123000Z"
    assert envelope["payload"] == {name: message[name] for name in PAYLOAD_FIELDS}


def test_sequence_counts_per_connection(hub: Hub) -> None:
    # A gap tells the client it missed something and should refetch (§9.5).
    operator = connect(hub, Role.OPERATOR)
    head = connect(hub, Role.HEAD_OF_SECURITY)

    hub.deliver(announced("incident.created"), now=NOW)
    hub.deliver(announced("escalation.raised"), now=NOW)  # HOS only
    hub.deliver(announced("incident.updated"), now=NOW)

    assert [m["sequence"] for m in queued(operator)] == [1, 2]
    assert [m["sequence"] for m in queued(head)] == [1, 2, 3]


# Clients that cannot keep up


def test_full_queue_closes_that_client_only(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub_module, "QUEUE_SIZE", 2)
    slow = connect(hub, Role.OPERATOR)
    fast = connect(hub, Role.HEAD_OF_SECURITY)

    for _ in range(2):
        hub.deliver(announced(), now=NOW)
        queued(fast)  # its writer keeps up
    # The third does not fit: the slow one is closed, never left behind.
    reached = hub.deliver(announced(), now=NOW)

    assert reached == {Role.HEAD_OF_SECURITY}
    assert slow.close_code == 4429
    assert len(queued(fast)) == 1
    assert fast.close_code is None


def test_closing_client_gets_nothing_more(hub: Hub) -> None:
    client = connect(hub, Role.OPERATOR)
    client.close(4401)

    assert hub.deliver(announced(), now=NOW) == set()
    assert queued(client) == []


def test_role_change_takes_effect(hub: Hub) -> None:
    # The heartbeat re-reads the user and updates the role.
    client = connect(hub, Role.OPERATOR)
    client.role = Role.ADMINISTRATOR

    assert hub.deliver(announced(), now=NOW) == set()
    assert queued(client) == []


# Resync and logout


def test_resync_reaches_every_client_in_sequence(hub: Hub) -> None:
    # After a listener reconnect, even the Administrator: it refetches too.
    operator = connect(hub, Role.OPERATOR)
    admin = connect(hub, Role.ADMINISTRATOR)
    hub.deliver(announced(), now=NOW)

    hub.resync(now=NOW)

    assert [(m["type"], m["sequence"]) for m in queued(operator)] == [
        ("incident.created", 1),
        ("resync", 2),
    ]
    assert queued(admin) == [
        {
            "type": "resync",
            "schema_version": "1.0",
            "sequence": 1,
            "server_time": "2026-12-05T09:00:00.123000Z",
        }
    ]


def test_logout_closes_only_that_session(hub: Hub) -> None:
    # The same user on two devices: only the one that logged out closes.
    phone = connect(hub, Role.OPERATOR, session="hash-phone")
    desk = connect(hub, Role.OPERATOR, session="hash-desk")

    hub.revoke("hash-phone")

    assert phone.close_code == 4401
    assert desk.close_code is None


# Messages it does not understand


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(announced("camera.exploded"), id="unknown type"),
        pytest.param({"type": "incident.created"}, id="fields missing"),
        pytest.param({}, id="empty"),
    ],
)
def test_message_not_understood_is_skipped(hub: Hub, message: dict[str, Any]) -> None:
    client = connect(hub, Role.OPERATOR)

    assert hub.deliver(message, now=NOW) == set()
    assert queued(client) == []
    assert client.close_code is None
