"""One MQTT event message in, one acknowledgement decision out (SRS §7.1, §7.5).

Face messages (ML contract) go through the same handler: they are saved and
acknowledged the same way. Heartbeats have a handler of their own at the end.

The broker sends an unacknowledged message again only after a reconnect. So
ACK means "saved, acknowledge it", and RETRY means "nothing was saved: do not
acknowledge, reconnect, and get it again".
"""

import hashlib
import logging
from collections import Counter
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.errors import describe, is_database_unavailable
from app.db.models import DeadLetter
from app.domain.event import FailureCode
from app.mqtt.events import EventLimits
from app.mqtt.heartbeat import InvalidHeartbeat, node_of, parse_heartbeat
from app.services.analytics import apply_heartbeat
from app.services.face_ingest import (
    FaceOutcome,
    ingest_face_message,
    is_face_topic,
)
from app.services.incidents import IncidentTimings
from app.services.ingest import (
    IngestOutcome,
    ingest_event,
    load_object,
    storable_payload,
)

logger = logging.getLogger(__name__)

# A message that fails this often for a reason other than a lost connection
# is given up, so it cannot block every message behind it forever.
MAX_ATTEMPTS = 3


class Ack(StrEnum):
    ACK = "ack"
    RETRY = "retry"


class EventMessageHandler:
    """Processes event and face messages one at a time; not for parallel use."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self._session_factory = session_factory
        self._max_future = timedelta(seconds=settings.event_max_future_seconds)
        self._timings = IncidentTimings.from_settings(settings)
        self._hold_for = timedelta(seconds=settings.face_hold_seconds)
        # Failed attempts per payload hash, for this process only. An entry
        # is removed once its message is saved or given up.
        self._failures: Counter[str] = Counter()

    async def handle(self, topic: str, payload: bytes, received_at: datetime) -> Ack:
        """Saves the outcome of one message and commits; never raises."""
        payload_hash = hashlib.sha256(payload).hexdigest()
        limits = EventLimits(received_at=received_at, max_future=self._max_future)
        try:
            async with self._session_factory() as session:
                if is_face_topic(topic):
                    outcome: IngestOutcome | FaceOutcome = await ingest_face_message(
                        session,
                        payload,
                        topic=topic,
                        received_at=received_at,
                        hold_for=self._hold_for,
                    )
                else:
                    outcome = await ingest_event(
                        session,
                        payload,
                        topic=topic,
                        limits=limits,
                        timings=self._timings,
                    )
                await session.commit()
        except Exception as error:
            return await self._failed(
                error,
                topic=topic,
                payload=payload,
                payload_hash=payload_hash,
                received_at=received_at,
            )

        self._failures.pop(payload_hash, None)
        logger.info(
            "event %s: topic=%s hash=%s", outcome.status.value, topic, payload_hash
        )
        return Ack.ACK

    async def _failed(
        self,
        error: Exception,
        *,
        topic: str,
        payload: bytes,
        payload_hash: str,
        received_at: datetime,
    ) -> Ack:
        if is_database_unavailable(error):
            # Not counted: a valid alarm must not become a dead letter only
            # because the database was restarting.
            logger.warning(
                "event not saved, database unavailable (%s): topic=%s hash=%s",
                describe(error),
                topic,
                payload_hash,
            )
            return Ack.RETRY

        self._failures[payload_hash] += 1
        attempt = self._failures[payload_hash]
        logger.error(
            "event processing failed, attempt %d of %d (%s): topic=%s hash=%s",
            attempt,
            MAX_ATTEMPTS,
            describe(error),
            topic,
            payload_hash,
            # Our own errors get a traceback; SQL errors would print the
            # statement's parameters, which hold the event's values.
            exc_info=not isinstance(error, StatementError),
        )
        if attempt < MAX_ATTEMPTS:
            # A race on a unique key passes on the next try.
            return Ack.RETRY

        try:
            async with self._session_factory() as session:
                # The payload is kept when it can be (without face data), so
                # the alarm can be replayed once the cause is fixed.
                session.add(
                    DeadLetter(
                        received_at=received_at,
                        topic=topic,
                        failure_code=FailureCode.PROCESSING_ERROR.value,
                        payload_hash=payload_hash,
                        raw_payload=storable_payload(load_object(payload)),
                    )
                )
                await session.commit()
        except Exception as dead_letter_error:
            # Kept unacknowledged, and the count stays: the next delivery is
            # processed again, and if it fails the same way, it goes straight
            # to the dead letter.
            logger.error(
                "dead letter not saved (%s): topic=%s hash=%s",
                describe(dead_letter_error),
                topic,
                payload_hash,
            )
            return Ack.RETRY

        del self._failures[payload_hash]
        logger.error(
            "event given up after %d attempts: topic=%s hash=%s",
            MAX_ATTEMPTS,
            topic,
            payload_hash,
        )
        return Ack.ACK


class HeartbeatMessageHandler:
    """Applies ML heartbeats (SRS §15 F1); never raises.

    Unlike events, a heartbeat that fails is never retried: it is dropped,
    and the next one comes 5 s later. If even the Last Will fails to save,
    the heartbeat timeout marks the node lost a few seconds later.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def handle(self, topic: str, payload: bytes, received_at: datetime) -> bool:
        """True if the heartbeat was saved."""
        try:
            heartbeat = parse_heartbeat(payload)
        except InvalidHeartbeat as error:
            logger.warning("heartbeat dropped, %s: topic=%s", error, topic)
            return False
        if node_of(topic) != heartbeat.node_id:
            # Another node's name in the topic: which one is right is unknown.
            logger.warning(
                "heartbeat dropped, node_id differs from the topic: topic=%s", topic
            )
            return False
        try:
            async with self._session_factory() as session:
                applied = await apply_heartbeat(
                    session, heartbeat, received_at=received_at
                )
                await session.commit()
        except Exception as error:
            logger.error(
                "heartbeat not saved (%s): node=%s",
                describe(error),
                heartbeat.node_id,
                # As for events: SQL errors would print the parameters.
                exc_info=not isinstance(error, StatementError),
            )
            return False
        if applied.node_status is not None:
            logger.info(
                "analytics node %s is %s", heartbeat.node_id, applied.node_status
            )
        for code, status in sorted(applied.cameras.items()):
            logger.info("camera %s is %s", code, status)
        return True
