"""The connected realtime clients, and sending each one its messages (§9).

Pure Python: no database, no network of its own. The listener passes in
every announced change; the hub decides who may receive it and builds each
client's message.

The announced payload is never forwarded as it is: it also holds every
role's delivery-log ids. Each client message is built from an allow-list of
fields, in the SRS envelope (§9.2).
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol

from app.domain.incident import Role
from app.services.realtime import MessageType, audience

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "1.0"

# What a client may see of an announced change; nothing else is copied.
PAYLOAD_FIELDS = (
    "message_id",
    "incident_id",
    "version",
    "status",
    "incident_type",
    "severity",
    "camera_id",
    "sound",
)

# A client that cannot take a message this fast is dropped, so one slow
# browser cannot hold up everyone else's alarms. It reconnects and
# refetches (§9.5).
SEND_TIMEOUT = 5.0


class Sender(Protocol):
    """What the hub needs of a connection: Starlette's WebSocket has it."""

    async def send_json(self, data: Any) -> None: ...


@dataclass(eq=False)
class Client:
    """One connected browser. eq=False: two clients are never "equal"."""

    sender: Sender
    user_id: uuid.UUID
    # Updated when the heartbeat re-reads the user (a role change works at
    # once, §14.1).
    role: Role
    # Messages sent to this client so far: a gap tells it to refetch (§9.5).
    sequence: int = field(default=0)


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

    async def deliver(self, announced: dict[str, Any], *, now: datetime) -> set[Role]:
        """Sends this change to every client allowed to see it.

        Returns the roles it reached, for the delivery log. A client that
        fails or is too slow is dropped; the others still get the message.
        """
        try:
            message_type = MessageType(announced["type"])
            payload = {name: announced[name] for name in PAYLOAD_FIELDS}
        except (KeyError, ValueError, TypeError):
            # Ours, but from another version of the app: skipped, not fatal.
            logger.warning("realtime message not understood, skipped")
            return set()

        allowed = set(audience(message_type))
        receivers = [client for client in self._clients if client.role in allowed]
        sent = await asyncio.gather(
            *(self._send(client, message_type, payload, now) for client in receivers)
        )
        return {client.role for client, ok in zip(receivers, sent, strict=True) if ok}

    async def _send(
        self,
        client: Client,
        message_type: MessageType,
        payload: dict[str, Any],
        now: datetime,
    ) -> bool:
        client.sequence += 1
        envelope = {
            "type": message_type.value,
            "schema_version": SCHEMA_VERSION,
            "sequence": client.sequence,
            "server_time": now.isoformat().replace("+00:00", "Z"),
            "payload": payload,
        }
        try:
            await asyncio.wait_for(client.sender.send_json(envelope), SEND_TIMEOUT)
        except Exception:
            # Gone or stuck. It reconnects and refetches (§9.5).
            self.remove(client)
            return False
        return True
