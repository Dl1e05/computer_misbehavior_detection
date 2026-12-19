"""The event worker against a real broker and database (SRS §7.1, T-RES-05).

The worker commits for real, so these tests do not use the rolled-back
db_session; every test starts and ends with empty tables.
"""

import asyncio
import itertools
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable, Coroutine, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import aiomqtt
import pytest
from pydantic import SecretStr
from sqlalchemy import func, select, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from testcontainers.community.mqtt import MosquittoContainer

from app.config import Settings, get_settings
from app.db.models import (
    AnalyticsNode,
    Camera,
    Identification,
    Incident,
    ProcessedEvent,
    WorkerStatus,
)
from app.db.session import (
    UnsafeDatabaseRoleError,
    build_engine,
    check_app_role_is_limited,
    create_session_factory,
    wait_for_database,
)
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.camera import CameraSourceType, CameraStatus
from app.domain.worker import WorkerName
from app.mqtt.consumer import Ack, EventMessageHandler, HeartbeatMessageHandler
from app.mqtt.faces import FACE_TOPICS
from app.mqtt.heartbeat import HEARTBEAT_TOPICS
from app.services.ingest import IngestOutcome, ingest_event
from app.services.worker_status import save_worker_status
from app.workers import events as worker

TOPIC = "videoanalytics/v1/cameras/cam-01/events"
HEARTBEAT_TOPIC = "videoanalytics/v1/ml/ml-node-1/heartbeat"
FACE_TOPIC = "videoanalytics/v1/cameras/cam-01/participants"
# Long enough for a slow CI machine; a passing test returns much earlier.
TIMEOUT = 15.0


@pytest.fixture(scope="module")
def broker() -> Iterator[MosquittoContainer]:
    # The same image as compose.dev.yaml.
    with MosquittoContainer("eclipse-mosquitto:2") as container:
        yield container


@pytest.fixture
async def settings(
    migrated_db: Settings,
    broker: MosquittoContainer,
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[Settings]:
    monkeypatch.setenv("MQTT_HOST", broker.get_container_host_ip())
    monkeypatch.setenv("MQTT_PORT", str(broker.get_exposed_port(1883)))
    # Own session per test: no messages left over from another test.
    monkeypatch.setenv("MQTT_CLIENT_ID", f"be-events-{uuid.uuid4().hex[:8]}")
    monkeypatch.setattr(worker, "FIRST_DELAY", 0.1)
    get_settings.cache_clear()
    settings = get_settings()

    await _empty_tables(settings)
    try:
        yield settings
    finally:
        await _empty_tables(settings)


async def _empty_tables(settings: Settings) -> None:
    # As the owner: the app may not delete audit entries (BE-FR-75).
    owner = create_async_engine(settings.migration_database_url)
    try:
        async with owner.begin() as connection:
            await connection.execute(
                text(
                    "TRUNCATE cameras, audit_entries, dead_letters, "
                    "processed_events, analytics_nodes, notifications, "
                    "worker_status CASCADE"
                )
            )
            await connection.execute(
                text(
                    "UPDATE analytics_state SET status = 'lost', reason = NULL, "
                    "changed_at = now()"
                )
            )
    finally:
        await owner.dispose()


@pytest.fixture
async def sessions(
    settings: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = build_engine(settings)
    factory = create_session_factory(engine)
    async with factory() as session:
        session.add(
            Camera(
                code="cam-01",
                name="Camera 1",
                source_type=CameraSourceType.RTSP,
                source_ref="rtsp://media-server/cam-01",
            )
        )
        await session.commit()
    try:
        yield factory
    finally:
        await engine.dispose()


@pytest.fixture
def outcomes(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The status of every message the worker processes, in order."""
    seen: list[str] = []

    async def recording(*args: Any, **kwargs: Any) -> IngestOutcome:
        outcome = await ingest_event(*args, **kwargs)
        seen.append(outcome.status.value)
        return outcome

    monkeypatch.setattr("app.mqtt.consumer.ingest_event", recording)
    return seen


def fall(event_id: str | None = None) -> bytes:
    return json.dumps(
        {
            "schema_version": "1.0",
            "event_id": event_id or str(uuid.uuid4()),
            "event_type": "detection",
            "camera_id": "cam-01",
            # The worker sets received_at to now; any past time is valid.
            "occurred_at": "2026-10-25T09:14:03.217Z",
            "incident_type": "fall",
            "run_id": "run-1",
            "model_version": "fall-1.0",
            "participants": [{"track_id": 1, "confidence": 0.9}],
        }
    ).encode()


async def publish(
    settings: Settings, *payloads: bytes, topic: str = TOPIC, qos: int = 1
) -> None:
    """Publishes like ML: QoS 1, returns once the broker has each message."""
    async with aiomqtt.Client(
        settings.mqtt_host,
        settings.mqtt_port,
        identifier=f"ml-{uuid.uuid4().hex[:8]}",
    ) as client:
        for payload in payloads:
            await client.publish(topic, payload, qos=qos)


class Worker:
    """Starts and stops worker.run like a process would be."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(worker.run(self._settings))
        # Subscribed once the broker knows the session; publishing earlier
        # would reach no one on the very first start.
        await asyncio.sleep(0.5)

    async def stop(self) -> None:
        assert self._task is not None
        self._task.cancel()
        await asyncio.gather(self._task, return_exceptions=True)

    @property
    def task(self) -> asyncio.Task[None]:
        assert self._task is not None
        return self._task


@pytest.fixture
async def running(settings: Settings) -> AsyncIterator[Worker]:
    started = Worker(settings)
    try:
        yield started
    finally:
        if started._task is not None:
            await started.stop()


async def count(sessions: async_sessionmaker[AsyncSession], model: type[Any]) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


async def wait_until(condition: Callable[[], Coroutine[Any, Any, bool]]) -> None:
    # Polling is right here: the condition is a database row, which no
    # asyncio.Event can signal.
    async with asyncio.timeout(TIMEOUT):
        while not await condition():  # noqa: ASYNC110
            await asyncio.sleep(0.1)


async def processed(sessions: async_sessionmaker[AsyncSession], expected: int) -> None:
    async def done() -> bool:
        return await count(sessions, ProcessedEvent) == expected

    await wait_until(done)


async def test_event_is_saved_and_acknowledged(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    outcomes: list[str],
) -> None:
    await running.start()
    await publish(settings, fall())
    await processed(sessions, 1)
    assert await count(sessions, Incident) == 1

    # Acknowledged: a restart does not get it again.
    await running.stop()
    await running.start()
    await asyncio.sleep(1)
    assert outcomes == ["accepted"]


def face_of(event_id: str) -> bytes:
    return json.dumps(
        {
            "schema_version": "1.0",
            "event_id": event_id,
            "camera_id": "cam-01",
            "track_id": 1,
            "snapshot_quality": "ok",
            "embedding": [1.0] + [0.0] * 511,
            "embedding_model_version": "insightface-buffalo_l-1.0",
        }
    ).encode()


@pytest.mark.parametrize("face_first", [False, True])
async def test_face_message_is_saved_and_acknowledged(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    face_first: bool,
) -> None:
    # On its own topic, before or after its event (ML contract).
    event_id = str(uuid.uuid4())
    await running.start()
    if face_first:
        await publish(settings, face_of(event_id), topic=FACE_TOPIC)
        await publish(settings, fall(event_id))
    else:
        await publish(settings, fall(event_id))
        await publish(settings, face_of(event_id), topic=FACE_TOPIC)

    async def identified() -> bool:
        return await count(sessions, Identification) == 1

    await wait_until(identified)
    # Acknowledged: a restart gets nothing again.
    await running.stop()
    await running.start()
    await asyncio.sleep(1)
    assert await count(sessions, Identification) == 1


@pytest.mark.acceptance("T-RES-05")
async def test_events_published_while_offline_are_delivered(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    outcomes: list[str],
) -> None:
    # T-RES-05: the broker keeps them for the persistent session.
    await running.start()
    await running.stop()

    await publish(settings, fall(), fall())
    await running.start()

    await processed(sessions, 2)
    assert outcomes == ["accepted", "accepted"]


async def test_unsaved_message_comes_again(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The first try is "not saved"; the worker reconnects and the broker
    # sends it again, followed by the next message.
    real = EventMessageHandler.handle
    tries: list[bytes] = []

    async def first_try_fails(
        self: EventMessageHandler, topic: str, payload: bytes, received_at: datetime
    ) -> Ack:
        tries.append(payload)
        if len(tries) == 1:
            return Ack.RETRY
        return await real(self, topic, payload, received_at)

    monkeypatch.setattr(EventMessageHandler, "handle", first_try_fails)
    first, second = fall(), fall()
    await running.start()
    await publish(settings, first, second)

    await processed(sessions, 2)
    assert tries[:2] == [first, first]
    # Both saved; the second fall of the camera repeats the first (BE-FR-19).
    assert await count(sessions, Incident) == 1


async def test_crash_before_acknowledgement_gives_a_duplicate(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    outcomes: list[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Saved and committed, but the process dies before the PUBACK.
    def crash(client: aiomqtt.Client, message: aiomqtt.Message) -> None:
        raise RuntimeError("crash before ack")

    real_acknowledge = worker.acknowledge
    monkeypatch.setattr(worker, "acknowledge", crash)
    await running.start()
    await publish(settings, fall())
    # Stopped by the bug; the status report beside it stopped with it.
    with pytest.raises(ExceptionGroup) as stopped:
        await asyncio.wait_for(running.task, TIMEOUT)
    assert stopped.group_contains(RuntimeError, match="crash before ack")

    monkeypatch.setattr(worker, "acknowledge", real_acknowledge)
    await running.start()

    async def got_again() -> bool:
        return outcomes == ["accepted", "duplicate"]

    await wait_until(got_again)
    assert await count(sessions, Incident) == 1


async def test_retry_delay_grows_and_resets_after_progress(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Connecting is not progress: while a message keeps failing, the pause
    # doubles (0.1, 0.2, 0.4 s). A saved message starts it again at 0.1 s.
    monkeypatch.setattr(worker, "MAX_DELAY", 0.4)
    real = EventMessageHandler.handle
    first, second = fall(), fall()
    tries: dict[bytes, list[float]] = {first: [], second: []}
    failures = {first: 4, second: 1}

    async def fails_at_first(
        self: EventMessageHandler, topic: str, payload: bytes, received_at: datetime
    ) -> Ack:
        tries[payload].append(time.monotonic())
        if len(tries[payload]) <= failures[payload]:
            return Ack.RETRY
        return await real(self, topic, payload, received_at)

    monkeypatch.setattr(EventMessageHandler, "handle", fails_at_first)
    await running.start()
    await publish(settings, first, second)
    await processed(sessions, 2)

    pauses = [later - earlier for earlier, later in itertools.pairwise(tries[first])]
    # Each pause also holds a reconnect, so compare them with each other.
    assert pauses[2] > pauses[0] + 0.2  # 0.4 s against 0.1 s
    after_progress = tries[second][1] - tries[second][0]
    assert after_progress < pauses[2] - 0.15


# Heartbeats


def heartbeat(status: str = "online") -> bytes:
    message: dict[str, Any] = {
        "schema_version": "1.0",
        "node_id": "ml-node-1",
        "run_id": "run-1",
        "status": status,
    }
    if status == "online":
        message["sent_at"] = "2026-12-05T09:00:00.000Z"
        message["cameras"] = [{"camera_id": "cam-01", "status": "online"}]
    return json.dumps(message).encode()


async def node_status(
    sessions: async_sessionmaker[AsyncSession],
) -> AnalyticsNode | None:
    async with sessions() as session:
        return await session.get(AnalyticsNode, "ml-node-1")


async def node_is(
    sessions: async_sessionmaker[AsyncSession], status: AnalyticsNodeStatus
) -> None:
    async def reached() -> bool:
        node = await node_status(sessions)
        return node is not None and node.status is status

    await wait_until(reached)


async def connect_with_will(settings: Settings, will: bytes) -> asyncio.StreamWriter:
    """Connects like ML with a Last Will (MQTT 3.1.1 CONNECT, by hand).

    By hand because an MQTT client library always says goodbye properly,
    and then the broker sends no will. Closing this socket does not.
    """

    def text(value: bytes) -> bytes:
        return len(value).to_bytes(2, "big") + value

    # Flags: will retain 0, will QoS 1 (0x08), will flag (0x04), clean (0x02).
    body = (
        text(b"MQTT")
        + bytes([4, 0x0E])
        + (60).to_bytes(2, "big")
        + text(f"ml-will-{uuid.uuid4().hex[:8]}".encode())
        + text(HEARTBEAT_TOPIC.encode())
        + text(will)
    )
    # Remaining length: 7 bits per byte, the high bit says "more follows".
    length, size = b"", len(body)
    while True:
        size, digit = divmod(size, 128)
        length += bytes([digit | (0x80 if size else 0)])
        if not size:
            break
    reader, writer = await asyncio.open_connection(
        settings.mqtt_host, settings.mqtt_port
    )
    writer.write(b"\x10" + length + body)
    await writer.drain()
    connack = await asyncio.wait_for(reader.readexactly(4), TIMEOUT)
    assert connack == bytes([0x20, 2, 0, 0]), connack  # accepted
    return writer


async def test_heartbeat_updates_the_node_and_its_cameras(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    outcomes: list[str],
) -> None:
    await running.start()
    # Like ML: heartbeats at QoS 0, events at QoS 1, on one connection.
    await publish(settings, heartbeat(), topic=HEARTBEAT_TOPIC, qos=0)
    await publish(settings, fall())

    await node_is(sessions, AnalyticsNodeStatus.ONLINE)
    await processed(sessions, 1)
    async with sessions() as session:
        camera = await session.scalar(select(Camera).where(Camera.code == "cam-01"))
    assert camera is not None
    assert camera.status is CameraStatus.ONLINE
    assert outcomes == ["accepted"]


@pytest.fixture
def handled(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    """Every heartbeat payload the worker handles, in order."""
    real = HeartbeatMessageHandler.handle
    seen: list[bytes] = []

    async def recording(
        self: HeartbeatMessageHandler,
        topic: str,
        payload: bytes,
        received_at: datetime,
    ) -> bool:
        seen.append(payload)
        return await real(self, topic, payload, received_at)

    monkeypatch.setattr(HeartbeatMessageHandler, "handle", recording)
    return seen


async def test_last_will_marks_the_node_lost_once(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    handled: list[bytes],
) -> None:
    await running.start()
    await publish(settings, heartbeat(), topic=HEARTBEAT_TOPIC, qos=0)
    await node_is(sessions, AnalyticsNodeStatus.ONLINE)

    ml = await connect_with_will(settings, heartbeat("offline"))
    ml.transport.abort()  # the connection dies without a DISCONNECT
    await node_is(sessions, AnalyticsNodeStatus.LOST)

    node = await node_status(sessions)
    assert node is not None
    assert node.lost_reason is AnalyticsLossReason.NODE_OFFLINE
    # The will came at QoS 1 and was acknowledged: a restart does not get it
    # again.
    await running.stop()
    await running.start()
    await asyncio.sleep(1)
    assert handled == [heartbeat(), heartbeat("offline")]


async def test_last_will_sent_while_the_worker_was_down_is_not_kept(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    handled: list[bytes],
) -> None:
    # Kept, it would arrive after the restart with the time of arrival and
    # could mark lost a node that has restarted since. A node that really
    # died is marked lost by the heartbeat timeout (timers worker).
    await running.start()
    await publish(settings, heartbeat(), topic=HEARTBEAT_TOPIC, qos=0)
    await node_is(sessions, AnalyticsNodeStatus.ONLINE)
    await running.stop()

    ml = await connect_with_will(settings, heartbeat("offline"))
    ml.transport.abort()
    await asyncio.sleep(0.5)  # the broker notices the dead connection
    await running.start()
    await publish(settings, fall())
    # The event comes after anything the broker kept for us.
    await processed(sessions, 1)

    assert handled == [heartbeat()]
    node = await node_status(sessions)
    assert node is not None
    assert node.status is AnalyticsNodeStatus.ONLINE


class FakeClient:
    """Just enough of aiomqtt.Client for consume(): fixed messages."""

    def __init__(self, messages: list[aiomqtt.Message]) -> None:
        self._messages = messages
        self.subscribed: list[tuple[str, int]] = []
        self.acked: list[int] = []
        self._client = self  # acknowledge() calls client._client.ack

    async def subscribe(self, topic: str, qos: int) -> None:
        self.subscribed.append((topic, qos))

    def ack(self, mid: int, qos: int) -> None:
        self.acked.append(mid)

    @property
    async def messages(self) -> AsyncIterator[aiomqtt.Message]:
        for message in self._messages:
            yield message


class FakeHeartbeats:
    def __init__(self, broker: worker.BrokerState) -> None:
        self._broker = broker
        self.connected: list[bool] = []
        self.busy: list[bool] = []

    async def handle(self, topic: str, payload: bytes, received_at: datetime) -> bool:
        self.connected.append(self._broker.connected)
        self.busy.append(self._broker.busy_since is not None)
        return payload == b"saved"


async def test_a_saved_heartbeat_counts_as_progress() -> None:
    # On a site with few events the retry delay must still reset, or it
    # would stay above the heartbeat timeout after every reconnect.
    client = FakeClient(
        [
            aiomqtt.Message(HEARTBEAT_TOPIC, b"saved", 0, False, 1, None),
            aiomqtt.Message(HEARTBEAT_TOPIC, b"dropped", 0, False, 2, None),
        ]
    )
    progress: list[int] = []
    broker = worker.BrokerState()
    heartbeats = FakeHeartbeats(broker)

    await worker.consume(
        cast(aiomqtt.Client, client),
        cast(EventMessageHandler, None),
        cast(HeartbeatMessageHandler, heartbeats),
        lambda: progress.append(1),
        broker,
    )

    assert progress == [1]
    assert client.acked == [1, 2]  # both: a heartbeat is never sent again
    assert (HEARTBEAT_TOPICS, 0) in client.subscribed
    assert (FACE_TOPICS, 1) in client.subscribed
    # Connected while messages came; not once the connection ended. A
    # heartbeat is not an event.
    assert heartbeats.connected == [True, True]
    assert (broker.connected, broker.last_event_at) == (False, None)
    # Busy while each message is in work, not while waiting for the next.
    assert heartbeats.busy == [True, True]
    assert broker.busy_since is None


class SavingHandler:
    """Saves every message, as far as consume() can tell."""

    def __init__(self) -> None:
        self.topics: list[str] = []

    async def handle(self, topic: str, payload: bytes, received_at: datetime) -> Ack:
        self.topics.append(topic)
        return Ack.ACK


async def test_a_face_message_is_not_an_event_for_the_health_check() -> None:
    # last_event_at says when ML last reported an incident; a face message
    # only follows one.
    client = FakeClient([aiomqtt.Message(FACE_TOPIC, b"face", 1, False, 1, None)])
    handler = SavingHandler()
    broker = worker.BrokerState()

    await worker.consume(
        cast(aiomqtt.Client, client),
        cast(EventMessageHandler, handler),
        cast(HeartbeatMessageHandler, None),
        lambda: None,
        broker,
    )

    assert handler.topics == [FACE_TOPIC]
    assert client.acked == [1]
    assert broker.last_event_at is None


# Reporting for the health check (SRS §18.6, BE-FR-09)


async def worker_status(
    sessions: async_sessionmaker[AsyncSession],
) -> WorkerStatus | None:
    async with sessions() as session:
        return await session.get(WorkerStatus, WorkerName.EVENTS)


async def status_is(
    sessions: async_sessionmaker[AsyncSession], **expected: Any
) -> WorkerStatus:
    found: WorkerStatus | None = None

    async def reached() -> bool:
        nonlocal found
        found = await worker_status(sessions)
        return found is not None and all(
            getattr(found, name) == value for name, value in expected.items()
        )

    await wait_until(reached)
    assert found is not None
    return found


async def test_worker_reports_the_broker_and_the_last_event(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)
    await running.start()
    connected = await status_is(sessions, broker_connected=True)
    assert connected.last_event_at is None

    await publish(settings, heartbeat(), topic=HEARTBEAT_TOPIC, qos=0)
    await node_is(sessions, AnalyticsNodeStatus.ONLINE)
    await publish(settings, fall())
    await processed(sessions, 1)

    async with sessions() as session:
        incident = await session.scalar(select(Incident))
    assert incident is not None
    # The event's receive time; the heartbeat before it is not an event.
    await status_is(sessions, last_event_at=incident.created_received_at)


async def test_worker_reports_when_the_broker_is_down(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Nothing listens there: the worker keeps reconnecting, and keeps
    # reporting meanwhile.
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)
    down = settings.model_copy(update={"mqtt_port": 1})
    started = Worker(down)
    await started.start()
    try:
        first = await status_is(sessions, broker_connected=False)

        async def reported_again() -> bool:
            status = await worker_status(sessions)
            return status is not None and status.reported_at > first.reported_at

        await wait_until(reported_again)
        assert not started.task.done()  # still trying, not stopped
    finally:
        await started.stop()


async def test_report_survives_a_database_outage(
    settings: Settings,
    sessions: async_sessionmaker[AsyncSession],
    running: Worker,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)
    failures = 2

    async def down_twice(*args: Any, **kwargs: Any) -> None:
        nonlocal failures
        if failures:
            failures -= 1
            raise OperationalError("INSERT ...", {}, Exception("connection lost"))
        await save_worker_status(*args, **kwargs)

    monkeypatch.setattr("app.workers.events.save_worker_status", down_twice)
    await running.start()

    await status_is(sessions, broker_connected=True)
    warnings = [r for r in caplog.records if "status not saved" in r.getMessage()]
    assert len(warnings) == 2


async def test_a_bug_in_the_report_stops_the_worker(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def bug(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("bug in the report")

    monkeypatch.setattr("app.workers.events.save_worker_status", bug)

    with pytest.raises(ExceptionGroup) as stopped:
        async with asyncio.timeout(TIMEOUT):
            await worker.run(settings)
    assert stopped.group_contains(RuntimeError, match="bug in the report")


# Without a broker


async def test_worker_waits_for_the_database(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Started before Postgres is ready: retried, not a crash.
    tries = 0

    async def not_ready_twice(engine: AsyncEngine) -> None:
        nonlocal tries
        tries += 1
        if tries <= 2:
            raise ConnectionRefusedError
        await check_app_role_is_limited(engine)

    monkeypatch.setattr("app.db.session.check_app_role_is_limited", not_ready_twice)
    engine = build_engine(migrated_db)
    try:
        await wait_for_database(engine, first_delay=0.01)
    finally:
        await engine.dispose()
    assert tries == 3


async def test_worker_stops_on_an_unsafe_database_login(
    migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def unsafe(engine: AsyncEngine) -> None:
        raise UnsafeDatabaseRoleError("superuser")

    monkeypatch.setattr("app.db.session.check_app_role_is_limited", unsafe)
    engine = build_engine(migrated_db)
    try:
        # A timeout, so waiting forever fails instead of hanging the run.
        with pytest.raises(UnsafeDatabaseRoleError):
            async with asyncio.timeout(TIMEOUT):
                await wait_for_database(engine, first_delay=0.01)
    finally:
        await engine.dispose()


@pytest.mark.parametrize(("seconds", "stuck"), [(None, False), (29, False), (31, True)])
def test_stuck_means_one_message_in_work_too_long(
    seconds: float | None, stuck: bool
) -> None:
    broker = worker.BrokerState(
        busy_since=None if seconds is None else time.monotonic() - seconds
    )

    assert broker.stuck() is stuck


async def test_a_stuck_loop_stops_the_report(
    sessions: async_sessionmaker[AsyncSession],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The loop hangs inside a handler (e.g. a database call that never
    # returns): the row must age, so health shows the worker down.
    monkeypatch.setattr(worker, "REPORT_EVERY", 0.05)
    broker = worker.BrokerState(
        connected=True, busy_since=time.monotonic() - worker.STUCK_AFTER - 1
    )
    report = asyncio.create_task(
        worker.report_status(sessions, broker, datetime.now(UTC))
    )
    try:
        await asyncio.sleep(0.3)
        assert await worker_status(sessions) is None
        assert "a message has been in work for over 30s" in caplog.text

        broker.busy_since = None  # the message is done after all
        await status_is(sessions, broker_connected=True)
    finally:
        report.cancel()
        await asyncio.gather(report, return_exceptions=True)


EVENT_TOPIC = "videoanalytics/v1/cameras/cam-01/events"


class TimingHandler:
    """Takes a while over each message, as under load."""

    def __init__(self) -> None:
        self.received: list[datetime] = []

    async def handle(self, topic: str, payload: bytes, received_at: datetime) -> Ack:
        self.received.append(received_at)
        await asyncio.sleep(0.05)
        return Ack.ACK


async def test_received_at_is_when_the_message_came_not_when_its_turn_came() -> None:
    # Two events arrive together; the second waits while the first is saved.
    # The alarm latency (BE-NFR-03) must include that wait.
    queue = worker.ArrivalQueue()
    messages = [
        aiomqtt.Message(EVENT_TOPIC, b"{}", 1, False, mid, None) for mid in (1, 2)
    ]
    before = datetime.now(UTC)
    for message in messages:
        queue.put_nowait(message)
    after = datetime.now(UTC)
    # Their turn comes clearly later than they came.
    await asyncio.sleep(0.02)
    handler = TimingHandler()

    await worker.consume(
        cast(aiomqtt.Client, FakeClient([queue.get_nowait(), queue.get_nowait()])),
        cast(EventMessageHandler, handler),
        cast(HeartbeatMessageHandler, None),
        lambda: None,
        worker.BrokerState(),
    )

    assert all(before <= moment <= after for moment in handler.received)
    # A message that never went through the queue: now.
    late = worker.arrived_at(aiomqtt.Message(EVENT_TOPIC, b"", 1, False, 3, None))
    assert late >= after + timedelta(seconds=0.02)


async def test_the_client_notes_when_messages_come() -> None:
    settings = Settings.model_construct(
        mqtt_host="localhost",
        mqtt_port=1883,
        mqtt_username="be",
        mqtt_password=SecretStr("p"),
        mqtt_client_id="be-test",
    )
    client = worker.new_client(settings)
    assert isinstance(client._queue, worker.ArrivalQueue)
