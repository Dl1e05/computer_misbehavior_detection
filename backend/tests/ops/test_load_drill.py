"""The load drill: its screen, reads and sends, and the check on the stand."""

import asyncio
import dataclasses
import json
import shutil
import ssl
import subprocess
import uuid
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from websockets.asyncio.server import ServerConnection, serve

from app.config import Settings
from app.db.models import Camera, DeadLetter, Notification, ProcessedEvent
from app.domain.incident import IncidentType, Role
from app.mqtt.events import EventLimits, MlEvent, parse_event
from app.ops import load_drill as drill
from app.ops.drill_plan import DrillCamera, event_id, plan
from app.services.incidents import IncidentTimings, create_from_detection
from app.services.latency import AlarmLatencies

OURS = str(uuid.uuid4())
OTHER = str(uuid.uuid4())


# The screen, against a TLS WebSocket server of its own


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    openssl = shutil.which("openssl")
    assert openssl, "openssl is needed"
    folder = tmp_path_factory.mktemp("tls")
    cert, key = folder / "cert.pem", folder / "key.pem"
    subprocess.run(  # noqa: S603 - fixed arguments, openssl from PATH
        # Not -quiet: OpenSSL before 3.2 (the CI runner's) refuses it.
        [openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
         "-days", "1", "-subj", "/CN=localhost",
         "-addext", "subjectAltName=DNS:localhost",
         "-keyout", str(key), "-out", str(cert)],
        check=True,
        capture_output=True,
    )  # fmt: skip
    return cert, key


def alarm(camera_id: str, incident_id: str) -> str:
    return json.dumps(
        {
            "type": "incident.created",
            "payload": {"incident_id": incident_id, "camera_id": camera_id},
        }
    )


async def test_the_screen_counts_our_alarms_and_comes_back(
    certificate: tuple[Path, Path],
) -> None:
    cert, key = certificate
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_tls.load_cert_chain(cert, key)
    seen: list[Any] = []

    async def stand(socket: ServerConnection) -> None:
        seen.append(json.loads(await socket.recv()))  # the login comes first
        await socket.send(json.dumps({"type": "ready"}))
        if len(seen) == 1:
            await socket.send(json.dumps({"type": "ping"}))
            seen.append(json.loads(await socket.recv()))
            await socket.send("not json")  # skipped, not the end of it
            await socket.send(json.dumps(["a", "list"]))
            await socket.send(json.dumps({"type": "incident.created", "payload": {}}))
            await socket.send(alarm(OURS, "i-1"))
            await socket.send(alarm(OTHER, "i-x"))  # another camera's
            await socket.send(alarm(OURS, "i-1"))  # the same one again
            await socket.close()  # the stand drops it: the screen comes back
        else:
            await socket.send(alarm(OURS, "i-2"))
            await socket.wait_closed()

    async with serve(stand, "localhost", 0, ssl=server_tls) as server:
        port = server.sockets[0].getsockname()[1]
        screen = drill.Screen(
            url=f"wss://localhost:{port}/api/v1/realtime",
            token="t-1",
            context=ssl.create_default_context(cafile=cert),
            cameras={OURS},
        )
        listening = asyncio.create_task(screen.run())
        try:
            async with asyncio.timeout(10):
                while len(screen.alarms) < 2:  # noqa: ASYNC110 - another task's state
                    await asyncio.sleep(0.05)
        finally:
            listening.cancel()

    assert seen[0] == {"type": "auth", "token": "t-1"}
    assert seen[1] == {"type": "pong"}
    assert seen[2] == {"type": "auth", "token": "t-1"}
    assert sorted(screen.alarms) == ["i-1", "i-2"]
    assert screen.reconnects == 1
    assert screen.unreadable == 3
    assert screen.ready.is_set()


async def test_a_screen_that_stopped_by_itself_is_reported() -> None:
    async def crash() -> None:
        raise KeyError("incident_id")

    async def forever() -> None:
        await asyncio.Event().wait()

    crashed = asyncio.create_task(crash())
    reading = asyncio.create_task(forever())
    await asyncio.sleep(0)
    assert isinstance(await drill._stop(crashed, reading), KeyError)
    assert reading.cancelled()

    listening = asyncio.create_task(forever())
    await asyncio.sleep(0)
    assert await drill._stop(listening, None) is None
    assert listening.cancelled()


async def test_the_screen_does_not_trust_another_certificate(
    certificate: tuple[Path, Path],
) -> None:
    cert, key = certificate
    server_tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_tls.load_cert_chain(cert, key)

    async def stand(socket: ServerConnection) -> None:
        await socket.send(json.dumps({"type": "ready"}))

    async with serve(stand, "localhost", 0, ssl=server_tls) as server:
        port = server.sockets[0].getsockname()[1]
        screen = drill.Screen(
            url=f"wss://localhost:{port}/api/v1/realtime",
            token="t-1",
            context=ssl.create_default_context(),  # the system's CAs only
            cameras={OURS},
        )
        listening = asyncio.create_task(screen.run())
        await asyncio.sleep(1.5)
        listening.cancel()

    assert not screen.ready.is_set()
    assert screen.reconnects >= 1


# Reading the feed and the card

Handler = Callable[[httpx.Request], httpx.Response]


def api(handler: Handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://stand"
    )


async def test_the_reader_reads_the_feed_and_the_newest_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    def stand(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.path)
        assert request.headers["Authorization"] == "Bearer t-1"
        return httpx.Response(500 if request.url.path.endswith("/broken") else 200)

    screen = drill.Screen(
        url="", token="", context=ssl.create_default_context(), cameras=set()
    )
    monkeypatch.setattr(drill, "POLL_EVERY", 0.01)
    async with api(stand) as client:
        reader = drill.Reader(
            api=client, headers={"Authorization": "Bearer t-1"}, screen=screen
        )
        reading = asyncio.create_task(reader.run())
        await asyncio.sleep(0.05)
        screen.alarms.update({"old": 1.0, "new": 2.0})
        await asyncio.sleep(0.05)
        screen.alarms["broken"] = 3.0
        await asyncio.sleep(0.05)
        reading.cancel()

    assert asked[0] == "/api/v1/incidents"
    cards = {path for path in asked if path != "/api/v1/incidents"}
    assert cards == {"/api/v1/incidents/new", "/api/v1/incidents/broken"}
    assert reader.feed_ms and reader.card_ms
    assert reader.failed == asked.count("/api/v1/incidents/broken") > 0


def cameras_api(items: list[dict[str, Any]], zones: dict[str, list[Any]]) -> Handler:
    def stand(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/cameras":
            return httpx.Response(200, json={"items": items})
        camera_id = request.url.path.split("/")[4]
        return httpx.Response(200, json={"items": zones.get(camera_id, [])})

    return stand


CAMERA_ITEMS = [
    {"id": f"id-{n}", "code": f"cam-0{n}", "enabled": n != 3} for n in (5, 1, 2, 3, 4)
]
ZONES = {
    "id-1": [
        {"id": "z-old", "version": 1, "active": False},
        {"id": "z-1", "version": 4, "active": True},
    ]
}


async def test_the_first_four_enabled_cameras_are_taken() -> None:
    async with api(cameras_api(CAMERA_ITEMS, ZONES)) as client:
        chosen = await drill.cameras_for(client, {}, [])

    assert chosen == [
        ("id-1", DrillCamera("cam-01", zone_id="z-1", zone_version=4)),
        ("id-2", DrillCamera("cam-02")),
        ("id-4", DrillCamera("cam-04")),
        ("id-5", DrillCamera("cam-05")),
    ]


async def test_cameras_asked_for_by_code() -> None:
    async with api(cameras_api(CAMERA_ITEMS, ZONES)) as client:
        chosen = await drill.cameras_for(client, {}, ["cam-05", "cam-02"])
        assert [camera.code for _, camera in chosen] == ["cam-05", "cam-02"]

        with pytest.raises(drill.DrillFailed, match="no enabled camera cam-03, cam-09"):
            await drill.cameras_for(client, {}, ["cam-09", "cam-03"])


async def test_too_few_cameras_or_a_refusal_stop_the_drill() -> None:
    async with api(cameras_api(CAMERA_ITEMS[:3], {})) as client:
        with pytest.raises(
            drill.DrillFailed, match="3 enabled cameras, the drill needs 4"
        ):
            await drill.cameras_for(client, {}, [])

    async with api(lambda request: httpx.Response(403)) as client:
        with pytest.raises(drill.DrillFailed, match="GET /api/v1/cameras answered 403"):
            await drill.cameras_for(client, {}, [])


async def test_a_refused_login_stops_the_drill() -> None:
    async with api(lambda request: httpx.Response(401)) as client:
        with pytest.raises(drill.DrillFailed, match="operator login refused"):
            await drill._login(client, "op", "wrong")


# Sending


class Broker:
    """Takes what the drill publishes."""

    def __init__(self) -> None:
        self.published: list[tuple[float, str, dict[str, Any], int]] = []

    async def publish(self, topic: str, payload: str, qos: int) -> None:
        loop = asyncio.get_running_loop()
        self.published.append((loop.time(), topic, json.loads(payload), qos))


async def test_every_step_is_published_at_its_time_at_qos_1() -> None:
    steps = plan([DrillCamera("cam-01")], run_id="r1", seconds=1, every=22)
    # Squeezed into a fraction of a second for the test.
    steps = [dataclasses.replace(step, at=step.at / 100) for step in steps]
    broker = Broker()
    started = asyncio.get_running_loop().time()

    behind = await drill._publish_all(broker, steps, "r1", started)  # type: ignore[arg-type]

    assert [qos for *_, qos in broker.published] == [1] * len(steps)
    assert [event["event_id"] for _, _, event, _ in broker.published] == [
        str(event_id("r1", step.number)) for step in steps
    ]
    for (sent_at, topic, _, _), step in zip(broker.published, steps, strict=True):
        assert topic == step.topic
        assert sent_at >= started + step.at
    assert 0 <= behind < 0.5


# The check on the stand

T0 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)


@pytest.fixture
async def camera(db_session: AsyncSession, camera_id: uuid.UUID) -> Camera:
    return await db_session.get_one(Camera, camera_id)


async def rang(session: AsyncSession, camera: Camera, at: datetime, kind: str) -> None:
    """An alarm received at `at` and sent to the operator 0.5 s later."""
    raw: dict[str, Any] = {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": camera.code,
        "occurred_at": at.isoformat(),
        "incident_type": kind,
        "run_id": "r1",
        "model_version": "m-1",
        "participants": [{"track_id": 1, "confidence": 0.9}],
    }
    if kind == "fire":
        raw["participants"] = []
        raw["bbox"] = [0.1, 0.1, 0.2, 0.2]
    event = parse_event(
        json.dumps(raw).encode(), EventLimits(received_at=at, max_future=timedelta(0))
    )
    assert isinstance(event, MlEvent)
    incident = await create_from_detection(
        session, event, camera=camera, zone=None, received_at=at, timings=TIMINGS
    )
    await session.execute(
        update(Notification)
        .where(
            Notification.incident_id == incident.id,
            Notification.target_role == Role.OPERATOR,
        )
        .values(delivered_at=at + timedelta(seconds=0.5))
    )


async def test_a_run_with_every_event_processed_meets_the_target(
    db_session: AsyncSession, camera: Camera
) -> None:
    for number in range(5):
        db_session.add(
            ProcessedEvent(
                event_id=event_id("r1", number), payload_hash="a" * 64, result={}
            )
        )
    await rang(db_session, camera, T0 + timedelta(seconds=1), "fall")
    await rang(db_session, camera, T0 + timedelta(seconds=2), "fire")
    # Another run's event, and an alarm outside the window: not counted.
    db_session.add(
        ProcessedEvent(event_id=event_id("r2", 0), payload_hash="a" * 64, result={})
    )
    await rang(db_session, camera, T0 + timedelta(hours=2), "fall")
    await db_session.flush()

    result = await drill.check_run(
        db_session,
        run_id="r1",
        events=5,
        alarms=2,
        since=T0,
        until=T0 + timedelta(hours=1),
    )

    assert (result.processed, result.rejected, result.lost) == (5, 0, 0)
    assert result.latencies.seconds == [0.5, 0.5]
    # Too few alarms for the latency target, the rest is in order.
    assert result.problems() == ["only 2 alarms, at least 30 needed"]


async def test_lost_and_rejected_events_are_found(db_session: AsyncSession) -> None:
    db_session.add(
        ProcessedEvent(event_id=event_id("r1", 0), payload_hash="a" * 64, result={})
    )
    db_session.add(
        DeadLetter(
            received_at=T0,
            topic="videoanalytics/v1/cameras/cam-01/events",
            failure_code="UNKNOWN_CAMERA",
            payload_hash="b" * 64,
            raw_payload={"event_id": str(event_id("r1", 1))},
        )
    )
    # The same rejection again (its PUBACK was lost): still one event.
    db_session.add(
        DeadLetter(
            received_at=T0 + timedelta(seconds=1),
            topic="videoanalytics/v1/cameras/cam-01/events",
            failure_code="UNKNOWN_CAMERA",
            payload_hash="b" * 64,
            raw_payload={"event_id": str(event_id("r1", 1))},
        )
    )
    # Rejected once, then processed: processed, not both.
    db_session.add(
        ProcessedEvent(event_id=event_id("r1", 2), payload_hash="d" * 64, result={})
    )
    db_session.add(
        DeadLetter(
            received_at=T0,
            topic="videoanalytics/v1/cameras/cam-01/events",
            failure_code="UNKNOWN_CAMERA",
            payload_hash="d" * 64,
            raw_payload={"event_id": str(event_id("r1", 2))},
        )
    )
    # A dead letter that could not be read: not ours to name.
    db_session.add(
        DeadLetter(
            received_at=T0,
            topic="videoanalytics/v1/cameras/cam-01/events",
            failure_code="MALFORMED_JSON",
            payload_hash="c" * 64,
            raw_payload=None,
        )
    )
    await db_session.flush()

    result = await drill.check_run(
        db_session,
        run_id="r1",
        events=5,
        alarms=1,
        since=T0,
        until=T0 + timedelta(hours=1),
    )

    assert (result.processed, result.rejected, result.lost) == (2, 1, 2)
    assert result.problems()[:3] == [
        "2 events lost",
        "1 events rejected",
        "0 alarms in the window, the run made 1",
    ]


def checked(**changes: Any) -> drill.Checked:
    values: dict[str, Any] = {
        "events": 60,
        "processed": 60,
        "rejected": 0,
        "alarms": 30,
        "latencies": AlarmLatencies(
            seconds=[0.2] * 30, by_type=Counter({IncidentType.FALL: 30}), not_sent=0
        ),
    }
    return drill.Checked(**(values | changes))


def test_the_check_report() -> None:
    assert drill.check_report(checked()) == [
        "events of the run: 60; processed 60, rejected 0, lost 0",
        "alarms the run made: 30",
        "alarms received: 30 (fall 30)",
        "sent to OPERATOR screens: 30; not sent (no OPERATOR screen connected): 0",
        "receipt to realtime send: p50 0.200 s, p95 0.200 s, max 0.200 s "
        "(target: p95 at most 3 s over at least 30 alarms)",
        "target met",
    ]
    assert drill.check_report(checked(processed=59))[-1] == (
        "target not met: 1 events lost"
    )


def sent(**changes: Any) -> drill.Sent:
    values: dict[str, Any] = {
        "run_id": "r1",
        "cameras": ["cam-01", "cam-02"],
        "since": T0,
        "until": T0 + timedelta(minutes=5),
        "events": 60,
        "alarms": 40,
        "on_screen": 40,
        "reconnects": 0,
        "behind": 0.04,
        "feed_ms": [10.0, 30.0],
        "card_ms": [],
        "failed_reads": 0,
    }
    return drill.Sent(**(values | changes))


def test_the_send_report_says_what_to_run_next() -> None:
    lines = drill.sent_report(sent())
    assert lines[:6] == [
        "run r1: 2026-12-01T10:00:00Z to 2026-12-01T10:05:00Z, cameras cam-01, cam-02",
        "events sent: 60, each acknowledged by the broker; "
        "at most 0.0 s behind the plan",
        "alarms on the operator screen: 40 of 40",
        "feed, as the screen reads it (with TLS and proxies): "
        "2 reads, p50 10 ms, p95 30 ms",
        "card, as the screen reads it: no reads",
        "all as expected",
    ]
    check = lines[7].split()
    # The check runs exactly as printed.
    assert check[:5] == ["docker", "compose", "exec", "api", "python"]
    assert check[7] == "check"
    assert check[8:] == [
        "--run-id", "r1", "--events", "60", "--alarms", "40",
        "--since", "2026-12-01T10:00:00Z", "--until", "2026-12-01T10:05:00Z",
    ]  # fmt: skip
    assert "--since 2026-12-01T10:00:00Z api" in lines[8]


def test_the_window_printed_holds_the_whole_run() -> None:
    lines = drill.sent_report(
        sent(
            since=T0 + timedelta(seconds=0.75),
            until=T0 + timedelta(minutes=5, seconds=0.25),
        )
    )
    # Down for the start, up for the end: never a part of the run outside.
    assert "--since 2026-12-01T10:00:00Z --until 2026-12-01T10:05:01Z" in lines[7]
    assert lines[0].startswith("run r1: 2026-12-01T10:00:00Z to 2026-12-01T10:05:01Z")


def test_what_the_send_finds_wrong() -> None:
    assert sent().problems() == []
    lines = drill.sent_report(
        sent(on_screen=39, reconnects=2, failed_reads=1, unreadable=2)
    )
    assert lines[2] == (
        "alarms on the operator screen: 39 of 40 (the socket reconnected 2 times)"
    )
    assert lines[5] == (
        "not as expected: 39 of 40 alarms reached the screen; "
        "1 feed or card reads failed; 2 realtime messages could not be read"
    )


# The command


def test_the_printed_check_command_is_accepted(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    asked: dict[str, Any] = {}

    async def fake(settings: Settings, **run: Any) -> drill.Checked:
        asked.update(run)
        return checked()

    monkeypatch.setattr(drill, "measure_run", fake)
    monkeypatch.setattr(drill, "get_settings", lambda: None)
    command = drill.sent_report(sent())[7].split()

    assert drill.main(command[7:]) == 0
    assert asked == {
        "run_id": "r1",
        "events": 60,
        "alarms": 40,
        "since": T0,
        "until": T0 + timedelta(minutes=5),
    }
    assert capsys.readouterr().out.endswith("target met\n")

    async def rejected(settings: Settings, **run: Any) -> drill.Checked:
        return checked(rejected=1, processed=59)

    monkeypatch.setattr(drill, "measure_run", rejected)
    assert drill.main(command[7:]) == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--until", "2026-12-01T09:00:00Z"],
        ["--events", "-1"],
        ["--since", "2026-12-01T10:00:00"],
    ],
    ids=["until-before-since", "negative", "no-zone"],
)
def test_the_check_refuses_wrong_arguments(
    extra: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def never(settings: Settings, **run: Any) -> drill.Checked:
        raise AssertionError("checked anyway")

    monkeypatch.setattr(drill, "measure_run", never)
    base = ["check", "--run-id", "r1", "--events", "1", "--alarms", "1",
            "--since", "2026-12-01T10:00:00Z",
            "--until", "2026-12-01T11:00:00Z"]  # fmt: skip
    with pytest.raises(SystemExit) as stopped:
        drill.main(base + extra)
    assert stopped.value.code == 2


def test_the_check_without_a_database_exits_2(
    migrated_db: Settings,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = migrated_db.model_copy(
        update={"db_password": SecretStr("not-the-password")}
    )
    monkeypatch.setattr(drill, "get_settings", lambda: broken)
    args = ["check", "--run-id", "r1", "--events", "1", "--alarms", "1",
            "--since", "2026-12-01T10:00:00Z",
            "--until", "2026-12-01T11:00:00Z"]  # fmt: skip

    assert drill.main(args) == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("load drill: the database cannot be used (")
    assert "not-the-password" not in err


async def test_measure_run_reads_the_database(migrated_db: Settings) -> None:
    result = await drill.measure_run(
        migrated_db,
        run_id=uuid.uuid4().hex,
        events=3,
        alarms=0,
        since=T0,
        until=T0 + timedelta(seconds=1),
    )
    assert (result.processed, result.lost, result.latencies.received) == (0, 3, 0)


@pytest.mark.parametrize(
    ("env", "tty", "message"),
    [
        ({}, False, "DRILL_MQTT_PASSWORD is not set"),
        ({"DRILL_MQTT_PASSWORD": "m"}, False, "DRILL_OPERATOR_PASSWORD is not set"),
    ],
)
def test_send_needs_its_passwords_from_the_environment(
    env: dict[str, str],
    tty: bool,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for name in ("DRILL_MQTT_PASSWORD", "DRILL_OPERATOR_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr("sys.stdin.isatty", lambda: tty)

    async def never(*args: Any, **kwargs: Any) -> drill.Sent:
        raise AssertionError("sent anyway")

    monkeypatch.setattr(drill, "send", never)
    args = ["send", "--host", "stand", "--mqtt-ca", "ca.crt", "--mqtt-login", "ml",
            "--operator", "op"]  # fmt: skip

    assert drill.main(args) == 2
    assert capsys.readouterr() == ("", f"load drill: {message}\n")


def test_send_passes_its_arguments_and_reports(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DRILL_MQTT_PASSWORD", "m-secret")
    monkeypatch.setenv("DRILL_OPERATOR_PASSWORD", "o-secret")
    asked: dict[str, Any] = {}

    async def fake(
        stand: drill.Stand, logins: drill.Logins, **options: Any
    ) -> drill.Sent:
        asked.update(options, stand=stand, logins=logins)
        return sent(on_screen=39)

    monkeypatch.setattr(drill, "send", fake)
    args = ["send", "--host", "stand.test", "--https-port", "18443",
            "--mqtt-port", "18883", "--mqtt-ca", "ca.crt", "--https-ca", "root.crt",
            "--mqtt-login", "ml", "--operator", "op", "--camera", "cam-02",
            "--camera", "cam-01", "--minutes", "2", "--every", "30",
            "--repeat-window", "90"]  # fmt: skip

    assert drill.main(args) == 1
    assert asked["stand"] == drill.Stand(
        host="stand.test",
        https_port=18443,
        mqtt_port=18883,
        mqtt_ca=Path("ca.crt"),
        https_ca=Path("root.crt"),
    )
    assert asked["logins"] == drill.Logins("ml", "m-secret", "op", "o-secret")
    assert (asked["codes"], asked["seconds"], asked["every"]) == (
        ["cam-02", "cam-01"],
        120,
        30,
    )
    assert asked["repeat_window"] == timedelta(seconds=90)
    assert len(asked["run_id"]) == 8
    out = capsys.readouterr().out
    assert "not as expected: 39 of 40 alarms reached the screen" in out
    assert "secret" not in out


async def test_a_stand_that_cannot_be_reached_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("DRILL_MQTT_PASSWORD", "m")
    monkeypatch.setenv("DRILL_OPERATOR_PASSWORD", "o")
    args = ["send", "--host", "127.0.0.1", "--https-port", "1", "--mqtt-ca",
            "ca.crt", "--mqtt-login", "ml", "--operator", "op"]  # fmt: skip

    code = await asyncio.to_thread(drill.main, args)

    assert code == 2
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("load drill: the stand cannot be used (")
