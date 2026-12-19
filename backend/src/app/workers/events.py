"""Event worker: receives ML events over MQTT and saves them (SRS §7.1).

Also receives the face messages of incident participants (ML contract) and
the ML nodes' heartbeats on the same connection (SRS §15 F1),
and reports every few seconds whether it is connected to the broker, for the
health check (BE-FR-09).

Run one instance: python -m app.workers.events

A separate process, not part of the API: several API workers would share one
MQTT client id and keep disconnecting each other, and restarting the API must
not stop event intake.
"""

import asyncio
import logging
import signal
import time
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import aiomqtt
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings, get_settings
from app.db.errors import describe, is_database_unavailable
from app.db.session import (
    build_engine,
    create_session_factory,
    wait_for_database,
)
from app.domain.worker import WorkerName
from app.mqtt.consumer import (
    Ack,
    EventMessageHandler,
    HeartbeatMessageHandler,
)
from app.mqtt.faces import FACE_TOPICS
from app.mqtt.heartbeat import HEARTBEAT_TOPICS
from app.services.worker_status import REPORT_EVERY, save_worker_status

logger = logging.getLogger(__name__)

EVENT_TOPICS = "videoanalytics/v1/cameras/+/events"
# Pause before reconnecting: doubles after each failed connection.
FIRST_DELAY = 1.0
MAX_DELAY = 30.0


class _NotSaved(Exception):
    """A message was not saved; reconnecting makes the broker send it again."""


# A message still in work after this long means the loop is stuck (e.g. a
# database call that never returns): the worker stops reporting itself
# running, so health shows it down.
STUCK_AFTER = 30.0  # seconds


@dataclass
class BrokerState:
    """What the status report says about the loop, kept in memory."""

    # Connected and subscribed: messages can arrive.
    connected: bool = False
    # When the last ML event arrived, saved or not.
    last_event_at: datetime | None = None
    # time.monotonic() when the message in work arrived; None while waiting
    # for the next one (waiting is fine, however long).
    busy_since: float | None = None

    def stuck(self) -> bool:
        return (
            self.busy_since is not None
            and time.monotonic() - self.busy_since > STUCK_AFTER
        )


# When each message came from the broker, before it waited behind the ones
# ahead of it: an event's received_at, and so the alarm latency (BE-NFR-03),
# counts from here, also when the worker is busy.
_ARRIVED: weakref.WeakKeyDictionary[aiomqtt.Message, datetime] = (
    weakref.WeakKeyDictionary()
)


class ArrivalQueue(asyncio.Queue[aiomqtt.Message]):
    """aiomqtt's queue of incoming messages, noting when each came."""

    def put_nowait(self, item: aiomqtt.Message) -> None:
        _ARRIVED[item] = datetime.now(UTC)
        super().put_nowait(item)


def arrived_at(message: aiomqtt.Message) -> datetime:
    """When the message came; now for one that did not come through the queue."""
    return _ARRIVED.get(message) or datetime.now(UTC)


def new_client(settings: Settings) -> aiomqtt.Client:
    client = aiomqtt.Client(
        settings.mqtt_host,
        settings.mqtt_port,
        username=settings.mqtt_username,
        password=settings.mqtt_password.get_secret_value(),
        identifier=settings.mqtt_client_id,
        # Persistent session (BE-FR-01): the broker keeps our messages while
        # we are offline and sends unacknowledged ones again on reconnect.
        clean_session=False,
        queue_type=ArrivalQueue,
    )
    # paho acknowledges a QoS 1 message as soon as it arrives, before we have
    # saved it; a crash would then lose the alarm. aiomqtt 2.5 has no option
    # for manual acknowledgement, so it is set on the paho client inside.
    # Before connecting: the broker sends stored messages right away.
    client._client.manual_ack_set(True)
    return client


def acknowledge(client: aiomqtt.Client, message: aiomqtt.Message) -> None:
    client._client.ack(message.mid, message.qos)


async def consume(
    client: aiomqtt.Client,
    handler: EventMessageHandler,
    heartbeats: HeartbeatMessageHandler,
    on_saved: Callable[[], None],
    broker: BrokerState,
) -> None:
    """Saves and acknowledges messages one at a time, in arrival order.

    Raises _NotSaved when a message must come again; aiomqtt.MqttError when
    the connection is lost. Keeps broker up to date meanwhile.
    """
    await client.subscribe(EVENT_TOPICS, qos=1)
    # QoS 1 and the same acknowledgement after commit: a lost face message
    # would leave the participant without identification.
    await client.subscribe(FACE_TOPICS, qos=1)
    # QoS 0: the broker keeps nothing of it for us while we are offline. A
    # kept Last Will would arrive after a restart with the time of arrival,
    # and could mark a node lost that has restarted since. A node that died
    # meanwhile is marked lost by the heartbeat timeout instead.
    await client.subscribe(HEARTBEAT_TOPICS, qos=0)
    broker.connected = True
    try:
        async for message in client.messages:
            broker.busy_since = time.monotonic()
            try:
                await _handle(client, message, handler, heartbeats, on_saved, broker)
            finally:
                broker.busy_since = None
    finally:
        broker.connected = False


async def _handle(
    client: aiomqtt.Client,
    message: aiomqtt.Message,
    handler: EventMessageHandler,
    heartbeats: HeartbeatMessageHandler,
    on_saved: Callable[[], None],
    broker: BrokerState,
) -> None:
    received_at = arrived_at(message)
    topic = str(message.topic)
    if message.topic.matches(HEARTBEAT_TOPICS):
        saved = await heartbeats.handle(topic, message.payload, received_at)
        # Acknowledged even if not saved: a heartbeat is never sent again.
        acknowledge(client, message)
        if saved:
            # Progress, like a saved event: without it a site with few events
            # would keep the longest retry delay, longer than the heartbeat
            # timeout, after every reconnect.
            on_saved()
        return
    if not message.topic.matches(FACE_TOPICS):
        broker.last_event_at = received_at
    ack = await handler.handle(topic, message.payload, received_at)
    if ack is Ack.RETRY:
        raise _NotSaved
    acknowledge(client, message)
    on_saved()


async def report_status(
    sessions: async_sessionmaker[AsyncSession],
    broker: BrokerState,
    started_at: datetime,
) -> None:
    """Writes the worker's row every REPORT_EVERY seconds, until cancelled.

    Its own task: the message loop may wait on the broker for a long time,
    and the report must go on meanwhile, saying "not connected". But not
    while the loop is stuck on a message: then the row ages, and health
    shows the worker down.
    """
    while True:
        if broker.stuck():
            logger.warning(
                "status not saved: a message has been in work for over %.0fs",
                STUCK_AFTER,
            )
            await asyncio.sleep(REPORT_EVERY)
            continue
        try:
            async with sessions() as session:
                await save_worker_status(
                    session,
                    WorkerName.EVENTS,
                    started_at=started_at,
                    now=datetime.now(UTC),
                    broker_connected=broker.connected,
                    last_event_at=broker.last_event_at,
                )
                await session.commit()
        except Exception as error:
            # Anything else is a bug and stops the worker loudly.
            if not is_database_unavailable(error):
                raise
            logger.warning(
                "status not saved: database not reachable (%s)", describe(error)
            )
        await asyncio.sleep(REPORT_EVERY)


async def run(settings: Settings) -> None:
    """Consumes until cancelled, reconnecting after every failure.

    Cancelling is safe at any point: an unsaved message is rolled back, and
    a saved but unacknowledged one comes again and is a duplicate.
    """
    started_at = datetime.now(UTC)
    engine = build_engine(settings)
    try:
        await wait_for_database(engine, first_delay=FIRST_DELAY, max_delay=MAX_DELAY)
        sessions = create_session_factory(engine)
        broker = BrokerState()
        # A bug in either task cancels the other and stops the worker.
        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(report_status(sessions, broker, started_at))
            await _consume_forever(settings, sessions, broker)
    finally:
        await engine.dispose()


async def _consume_forever(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    broker: BrokerState,
) -> None:
    handler = EventMessageHandler(sessions, settings)
    heartbeats = HeartbeatMessageHandler(sessions)
    delay = FIRST_DELAY

    def saved() -> None:
        # Reset only after progress: connecting alone proves nothing, and a
        # message that keeps failing must not be retried every second.
        nonlocal delay
        delay = FIRST_DELAY

    while True:
        try:
            async with new_client(settings) as client:
                logger.info("connected to the MQTT broker")
                await consume(client, handler, heartbeats, saved, broker)
        except aiomqtt.MqttError as error:
            logger.warning("MQTT connection lost (%s), retry in %.0fs", error, delay)
        except _NotSaved:
            logger.warning("message not saved, reconnecting in %.0fs", delay)
        await asyncio.sleep(delay)
        delay = min(delay * 2, MAX_DELAY)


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
        logger.info("event worker stopped")


if __name__ == "__main__":
    main()
