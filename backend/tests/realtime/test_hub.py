"""The hub: who gets which message, and what it looks like (SRS §9)."""

import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any

import pytest

from app.domain.incident import Role
from app.realtime import hub as hub_module
from app.realtime.hub import PAYLOAD_FIELDS, Client, Hub

NOW = datetime(2026, 12, 5, 9, 0, 0, 123000, tzinfo=UTC)


class FakeSender:
    """Records what it was sent; can be made to fail or hang."""

    def __init__(self, *, fail: bool = False, hang: bool = False) -> None:
        self.sent: list[dict[str, Any]] = []
        self._fail = fail
        self._hang = hang

    async def send_json(self, data: Any) -> None:
        if self._fail:
            raise ConnectionResetError
        if self._hang:
            await asyncio.sleep(3600)
        self.sent.append(data)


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


def connect(hub: Hub, role: Role, sender: FakeSender | None = None) -> FakeSender:
    sender = sender or FakeSender()
    hub.add(Client(sender=sender, user_id=uuid.uuid4(), role=role))
    return sender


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
async def test_each_role_gets_only_what_it_may_see(
    hub: Hub, message_type: str, receivers: set[Role]
) -> None:
    senders = {role: connect(hub, role) for role in Role}

    reached = await hub.deliver(announced(message_type), now=NOW)

    assert reached == receivers
    got = {role for role, sender in senders.items() if sender.sent}
    assert got == receivers
    # Never anything about incidents for the Administrator.
    assert senders[Role.ADMINISTRATOR].sent == []


# What it looks like (§9.2)


async def test_message_is_built_from_an_allow_list(hub: Hub) -> None:
    # The announced payload also holds every role's delivery-log ids: an
    # operator must not see the Head of Security's.
    sender = connect(hub, Role.OPERATOR)
    message = announced(secret="must not travel")

    await hub.deliver(message, now=NOW)

    (envelope,) = sender.sent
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
    assert "notifications" not in envelope["payload"]
    assert "secret" not in envelope["payload"]


async def test_sequence_counts_per_connection(hub: Hub) -> None:
    # A gap tells the client it missed something and should refetch (§9.5).
    operator = connect(hub, Role.OPERATOR)
    head = connect(hub, Role.HEAD_OF_SECURITY)

    await hub.deliver(announced("incident.created"), now=NOW)
    await hub.deliver(announced("escalation.raised"), now=NOW)  # HOS only
    await hub.deliver(announced("incident.updated"), now=NOW)

    assert [m["sequence"] for m in operator.sent] == [1, 2]
    assert [m["sequence"] for m in head.sent] == [1, 2, 3]


# Broken clients


async def test_failing_client_is_dropped_and_others_still_get_it(hub: Hub) -> None:
    broken = connect(hub, Role.OPERATOR, FakeSender(fail=True))
    healthy = connect(hub, Role.OPERATOR)

    reached = await hub.deliver(announced(), now=NOW)

    assert reached == {Role.OPERATOR}
    assert len(healthy.sent) == 1
    assert [c.sender for c in hub.clients] == [healthy]
    del broken


async def test_slow_client_cannot_hold_up_the_others(
    hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(hub_module, "SEND_TIMEOUT", 0.05)
    connect(hub, Role.OPERATOR, FakeSender(hang=True))
    healthy = connect(hub, Role.HEAD_OF_SECURITY)

    async with asyncio.timeout(2):
        reached = await hub.deliver(announced(), now=NOW)

    assert reached == {Role.HEAD_OF_SECURITY}
    assert len(healthy.sent) == 1
    assert len(hub.clients) == 1


async def test_role_reached_only_if_some_client_got_it(hub: Hub) -> None:
    # For the delivery log: a role whose every client failed was not reached.
    connect(hub, Role.OPERATOR, FakeSender(fail=True))
    connect(hub, Role.HEAD_OF_SECURITY)

    assert await hub.deliver(announced(), now=NOW) == {Role.HEAD_OF_SECURITY}


async def test_role_change_takes_effect(hub: Hub) -> None:
    # The heartbeat re-reads the user and updates the role (step 3).
    sender = connect(hub, Role.OPERATOR)
    (client,) = hub.clients
    client.role = Role.ADMINISTRATOR

    assert await hub.deliver(announced(), now=NOW) == set()
    assert sender.sent == []


# Messages it does not understand


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(announced("camera.exploded"), id="unknown type"),
        pytest.param({"type": "incident.created"}, id="fields missing"),
        pytest.param({}, id="empty"),
    ],
)
async def test_message_not_understood_is_skipped(
    hub: Hub, message: dict[str, Any]
) -> None:
    sender = connect(hub, Role.OPERATOR)

    assert await hub.deliver(message, now=NOW) == set()
    assert sender.sent == []
    assert len(hub.clients) == 1
