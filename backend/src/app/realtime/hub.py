"""The connected realtime clients, and what each one is sent (SRS §9).

The hub never waits for a socket. Each client has its own queue (outbox);
the hub only puts messages into it, at once. Each connection's own writer
task sends from its queue, one message at a time, in order. So one slow
browser can never hold up anyone else's alarm.

A client that cannot keep up (its queue is full) is asked to close: the
browser reconnects and refetches (§9.5). It is never left connected while
silently missing alarms.

The announced payload is never forwarded as it is (it also holds every
role's delivery-log ids). Each client message is built from an allow-list
of fields, in the SRS envelope (§9.2).
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from app.domain.incident import Role
from app.services.realtime import (
    INCIDENT_MESSAGE_TYPES,
    MessageType,
    audience,
    utc_time,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

# What a client may see of an announced change, per message type; nothing
# else is copied. One list per kind of message, so an incident field can
# never travel in a status message, nor the other way round.
_INCIDENT_FIELDS = (
    "message_id",
    "incident_id",
    "version",
    "status",
    "incident_type",
    "severity",
    "camera_id",
    "clip_state",
    "participant_count",
    "sound",
)
PAYLOAD_FIELDS: dict[MessageType, tuple[str, ...]] = {
    **dict.fromkeys(INCIDENT_MESSAGE_TYPES, _INCIDENT_FIELDS),
    MessageType.IDENTIFICATION_UPDATED: (
        "message_id",
        "incident_id",
        "participant_id",
        "identification_id",
        "status",
    ),
    MessageType.CAMERA_STATUS_CHANGED: (
        "message_id",
        "camera_id",
        "status",
        "last_seen_at",
        "changed_at",
    ),
    MessageType.ANALYTICS_STATUS_CHANGED: (
        "message_id",
        "status",
        "reason",
        "changed_at",
    ),
}

# Messages waiting for one client. A full queue means the client is not
# keeping up: it is closed rather than left behind.
QUEUE_SIZE = 100

# Close codes the hub asks for (the WebSocket closes the socket).
CLOSE_UNAUTHENTICATED = 4401
CLOSE_TOO_SLOW = 4429


@dataclass(eq=False)
class Client:
    """One connected browser. eq=False: two clients are never "equal"."""

    user_id: uuid.UUID
    # Updated when the heartbeat re-reads the user (§14.1).
    role: Role
    # Which login it is, as stored (the token's HMAC): a logout of this
    # session closes this socket at once.
    session: str
    # Messages counted for this client: a gap tells it to refetch (§9.5).
    sequence: int = 0
    outbox: asyncio.Queue[dict[str, Any]] = field(
        default_factory=lambda: asyncio.Queue(QUEUE_SIZE)
    )
    # Set when the hub wants this socket closed, with the code.
    closing: asyncio.Event = field(default_factory=asyncio.Event)
    close_code: int | None = None

    def push(self, message: dict[str, Any]) -> bool:
        """Queues a message; a full queue closes the client instead."""
        try:
            self.outbox.put_nowait(message)
        except asyncio.QueueFull:
            self.close(CLOSE_TOO_SLOW)
            return False
        return True

    def close(self, code: int) -> None:
        if not self.closing.is_set():
            self.close_code = code
            self.closing.set()


class Hub:
    def __init__(self) -> None:
        self._clients: set[Client] = set()

    def add(self, client: Client) -> None:
        self._clients.add(client)

    def remove(self, client: Client) -> None:
        self._clients.discard(client)

    @property
    def clients(self) -> frozenset[Client]:
        return frozenset(self._clients)

    def deliver(self, announced: dict[str, Any], *, now: datetime) -> set[Role]:
        """Queues this change for every client allowed to see it.

        Returns the roles it was queued for, for the delivery log.
        """
        try:
            message_type = MessageType(announced["type"])
            payload = {name: announced[name] for name in PAYLOAD_FIELDS[message_type]}
        except (KeyError, ValueError, TypeError):
            # Ours, but from another version of the app: skipped, not fatal.
            logger.warning("realtime message not understood, skipped")
            return set()

        allowed = set(audience(message_type))
        reached: set[Role] = set()
        for client in list(self._clients):
            if client.role not in allowed or client.closing.is_set():
                continue
            client.sequence += 1
            queued = client.push(
                {
                    "type": message_type.value,
                    "schema_version": SCHEMA_VERSION,
                    "sequence": client.sequence,
                    "server_time": utc_time(now),
                    "payload": payload,
                }
            )
            if queued:
                reached.add(client.role)
        return reached

    def resync(self, *, now: datetime) -> None:
        """Tells every client it may have missed messages: refetch now.

        Sent after the listener reconnects: changes committed in between
        were not heard, and no client could tell from its sequence (§9.5).
        """
        for client in list(self._clients):
            client.sequence += 1
            client.push(
                {
                    "type": "resync",
                    "schema_version": SCHEMA_VERSION,
                    "sequence": client.sequence,
                    "server_time": utc_time(now),
                }
            )

    def revoke(self, session: str) -> None:
        """Closes every socket of this login (a logout): at once, §14.1."""
        for client in list(self._clients):
            if client.session == session:
                client.close(CLOSE_UNAUTHENTICATED)
