"""The load drill of the acceptance runs (T-NFR-01, T-NFR-02), in two halves.

1. send: from outside the stand, as ML and an operator would. Run it from
   backend/ on any machine that reaches the stand (uv run, no .env needed):

       DRILL_MQTT_PASSWORD=... DRILL_OPERATOR_PASSWORD=... \\
       uv run python -m app.ops.load_drill send --host <STAND_HOST> \\
           --mqtt-login <ML login> --mqtt-ca stand/certs/mqtt/ca.crt \\
           --operator <operator login> --https-ca stand-root.crt \\
           --minutes 30

   It logs in as the operator and keeps the realtime socket open, as a
   screen would (an alarm only counts as sent when a screen gets it). It
   publishes contract events for 4 cameras over MQTT TLS at QoS 1, each
   one acknowledged by the broker (what it sends: drill_plan), and reads
   the feed and a card every few seconds, as the screen does. Passwords
   come from the environment or are asked for, never from the command
   line (it shows in the process list).

2. check: on the stand, with the database, the command send prints:

       docker compose exec api python -m app.ops.load_drill check \\
           --run-id ... --events N --alarms A --since ... --until ...

   Every event of the run processed (none lost, none rejected), as many
   alarms as the run made, and the alarm latency target (services.latency).
   The API timings come from its log: python -m app.ops.latency api.

Both exit 0 when all is well, 1 when not, 2 when the stand or the database
cannot be used.
"""

import argparse
import asyncio
import getpass
import json
import os
import secrets
import ssl
import sys
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import aiomqtt
import httpx
from sqlalchemy import select
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import WebSocketException

from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.models import DeadLetter, ProcessedEvent
from app.db.session import build_engine, create_session_factory
from app.domain.incident import Role
from app.ops.drill_plan import (
    REPEAT_WINDOW,
    DrillCamera,
    Step,
    event_id,
    payload,
    plan,
)
from app.ops.latency import alarm_report
from app.services.latency import AlarmLatencies, alarm_latencies, percentile

CAMERAS = 4  # T-NFR-01: four sources
EVERY = 25.0  # seconds between one camera's incidents
POLL_EVERY = 5.0  # the screen reads the feed and a card this often
# After the last event: time for its alarm to reach the screen.
GRACE = 15.0
REQUEST_TIMEOUT = 10.0


class DrillFailed(Exception):
    """The stand could not be used: nothing was measured."""


# 1. send


@dataclass(frozen=True)
class Stand:
    host: str
    https_port: int
    mqtt_port: int
    mqtt_ca: Path
    # None: the system's trusted certificates (a real certificate).
    https_ca: Path | None

    @property
    def base_url(self) -> str:
        return f"https://{self.host}:{self.https_port}"

    def https_context(self) -> ssl.SSLContext:
        return ssl.create_default_context(cafile=self.https_ca)

    def mqtt_context(self) -> ssl.SSLContext:
        return ssl.create_default_context(cafile=self.mqtt_ca)


@dataclass(frozen=True)
class Logins:
    mqtt_login: str
    mqtt_password: str
    operator: str
    operator_password: str


@dataclass
class Screen:
    """An operator screen: the realtime socket, open for the whole run."""

    url: str
    token: str
    context: ssl.SSLContext
    # Ids of the drill's cameras: alarms of other cameras are not ours.
    cameras: set[str]
    # incident_id -> when its alarm arrived (time.monotonic()).
    alarms: dict[str, float] = field(default_factory=dict)
    reconnects: int = 0
    unreadable: int = 0
    ready: asyncio.Event = field(default_factory=asyncio.Event)

    async def run(self) -> None:
        """Listens until cancelled; after a lost connection, connects again."""
        while True:
            try:
                async with connect(
                    self.url, ssl=self.context, proxy=None, open_timeout=REQUEST_TIMEOUT
                ) as socket:
                    await socket.send(json.dumps({"type": "auth", "token": self.token}))
                    await self._listen(socket)
            except (OSError, TimeoutError, WebSocketException):
                pass
            # Alarms sent while it was away never reach it: the check shows it.
            self.reconnects += 1
            self.ready.clear()
            await asyncio.sleep(1)

    async def _listen(self, socket: ClientConnection) -> None:
        async for raw in socket:
            # One message it cannot read is skipped and counted: stopping
            # would lose every alarm after it without saying why.
            try:
                message = json.loads(raw)
            except ValueError:
                message = None
            if not isinstance(message, dict):
                self.unreadable += 1
                continue
            kind = message.get("type")
            if kind == "ping":
                await socket.send(json.dumps({"type": "pong"}))
            elif kind == "ready":
                self.ready.set()
            elif kind == "incident.created":
                found = message.get("payload")
                if not isinstance(found, dict) or not isinstance(
                    found.get("incident_id"), str
                ):
                    self.unreadable += 1
                elif found.get("camera_id") in self.cameras:
                    self.alarms.setdefault(found["incident_id"], time.monotonic())


@dataclass
class Reader:
    """Reads the feed and the newest card, as the screen does (BE-NFR-04)."""

    api: httpx.AsyncClient
    headers: dict[str, str]
    screen: Screen
    feed_ms: list[float] = field(default_factory=list)
    card_ms: list[float] = field(default_factory=list)
    failed: int = 0

    async def run(self) -> None:
        while True:
            await self._get("/api/v1/incidents", self.feed_ms)
            if self.screen.alarms:
                newest = max(self.screen.alarms, key=self.screen.alarms.__getitem__)
                await self._get(f"/api/v1/incidents/{newest}", self.card_ms)
            await asyncio.sleep(POLL_EVERY)

    async def _get(self, path: str, times: list[float]) -> None:
        started = time.perf_counter()
        try:
            response = await self.api.get(path, headers=self.headers)
        except httpx.HTTPError:
            self.failed += 1
            return
        if response.status_code == 200:
            times.append((time.perf_counter() - started) * 1000)
        else:
            self.failed += 1


@dataclass
class Sent:
    run_id: str
    cameras: list[str]
    since: datetime
    until: datetime
    events: int
    alarms: int
    on_screen: int
    reconnects: int
    # How far behind its plan the slowest event went out, in seconds.
    behind: float
    feed_ms: list[float]
    card_ms: list[float]
    failed_reads: int
    # Realtime messages the screen skipped: not JSON, or an alarm without its
    # incident.
    unreadable: int = 0

    def problems(self) -> list[str]:
        found = []
        if self.on_screen != self.alarms:
            found.append(f"{self.on_screen} of {self.alarms} alarms reached the screen")
        if self.failed_reads:
            found.append(f"{self.failed_reads} feed or card reads failed")
        if self.unreadable:
            found.append(f"{self.unreadable} realtime messages could not be read")
        return found


async def _login(api: httpx.AsyncClient, login: str, password: str) -> str:
    response = await api.post(
        "/api/v1/auth/login", json={"login": login, "password": password}
    )
    if response.status_code != 200:
        raise DrillFailed(f"operator login refused ({response.status_code})")
    token = response.json()["token"]
    if not isinstance(token, str):
        raise DrillFailed("operator login: no token in the answer")
    return token


async def _get_items(
    api: httpx.AsyncClient, path: str, headers: dict[str, str]
) -> list[dict[str, Any]]:
    response = await api.get(path, headers=headers)
    if response.status_code != 200:
        raise DrillFailed(f"GET {path} answered {response.status_code}")
    items = response.json()["items"]
    if not isinstance(items, list):
        raise DrillFailed(f"GET {path}: no list of items")
    return items


async def cameras_for(
    api: httpx.AsyncClient, headers: dict[str, str], codes: Sequence[str]
) -> list[tuple[str, DrillCamera]]:
    """(camera id, what the drill needs of it) for the cameras asked for,
    or the first CAMERAS enabled ones by code."""
    found = await _get_items(api, "/api/v1/cameras", headers)
    enabled = {item["code"]: item for item in found if item.get("enabled")}
    if codes:
        missing = sorted(set(codes) - set(enabled))
        if missing:
            raise DrillFailed(f"no enabled camera {', '.join(missing)}")
        chosen = list(codes)
    else:
        chosen = sorted(enabled)[:CAMERAS]
        if len(chosen) < CAMERAS:
            raise DrillFailed(
                f"{len(chosen)} enabled cameras, the drill needs {CAMERAS}"
            )
    result = []
    for code in chosen:
        camera = enabled[code]
        zones = await _get_items(api, f"/api/v1/cameras/{camera['id']}/zones", headers)
        zone = next((z for z in zones if z.get("active")), None)
        result.append(
            (
                str(camera["id"]),
                DrillCamera(
                    code=code,
                    zone_id=str(zone["id"]) if zone else None,
                    zone_version=int(zone["version"]) if zone else None,
                ),
            )
        )
    return result


async def _publish_all(
    mqtt: aiomqtt.Client, steps: list[Step], run_id: str, started: float
) -> float:
    """Sends every step at its time; returns how far behind it went at most."""
    behind = 0.0
    loop = asyncio.get_running_loop()
    for step in steps:
        wait = started + step.at - loop.time()
        if wait > 0:
            await asyncio.sleep(wait)
        behind = max(behind, -wait)
        event = payload(step, run_id=run_id, now=datetime.now(UTC))
        # QoS 1: returns once the broker has acknowledged it.
        await mqtt.publish(step.topic, json.dumps(event), qos=1)
    return behind


async def send(
    stand: Stand,
    logins: Logins,
    *,
    codes: Sequence[str],
    seconds: float,
    every: float,
    run_id: str,
    repeat_window: timedelta = REPEAT_WINDOW,
    grace: float = GRACE,
) -> Sent:
    async with httpx.AsyncClient(
        base_url=stand.base_url, verify=stand.https_context(), timeout=REQUEST_TIMEOUT
    ) as api:
        token = await _login(api, logins.operator, logins.operator_password)
        headers = {"Authorization": f"Bearer {token}"}
        chosen = await cameras_for(api, headers, codes)
        steps = plan(
            [camera for _, camera in chosen],
            run_id=run_id,
            seconds=seconds,
            every=every,
            repeat_window=repeat_window,
        )
        screen = Screen(
            url=f"wss://{stand.host}:{stand.https_port}/api/v1/realtime",
            token=token,
            context=stand.https_context(),
            cameras={camera_id for camera_id, _ in chosen},
        )
        reader = Reader(api=api, headers=headers, screen=screen)
        listening = asyncio.create_task(screen.run())
        reading: asyncio.Task[None] | None = None
        try:
            try:
                await asyncio.wait_for(screen.ready.wait(), REQUEST_TIMEOUT)
            except TimeoutError:
                raise DrillFailed("the realtime socket did not open") from None
            reading = asyncio.create_task(reader.run())
            since = datetime.now(UTC)
            async with aiomqtt.Client(
                stand.host,
                stand.mqtt_port,
                username=logins.mqtt_login,
                password=logins.mqtt_password,
                identifier=f"load-drill-{run_id}",
                clean_session=True,
                tls_context=stand.mqtt_context(),
            ) as mqtt:
                behind = await _publish_all(
                    mqtt, steps, run_id, asyncio.get_running_loop().time()
                )
            alarms = sum(step.alarm for step in steps)
            waited = 0.0
            while len(screen.alarms) < alarms and waited < grace:
                await asyncio.sleep(0.5)
                waited += 0.5
        finally:
            stopped = await _stop(listening, reading)
        if stopped is not None:
            # Its alarms would all look lost.
            raise DrillFailed(
                f"the operator screen stopped listening ({type(stopped).__name__})"
            )
        return Sent(
            run_id=run_id,
            cameras=[camera.code for _, camera in chosen],
            since=since,
            until=datetime.now(UTC),
            events=len(steps),
            alarms=alarms,
            on_screen=len(screen.alarms),
            reconnects=screen.reconnects,
            behind=behind,
            feed_ms=reader.feed_ms,
            card_ms=reader.card_ms,
            failed_reads=reader.failed,
            unreadable=screen.unreadable,
        )


async def _stop(
    listening: asyncio.Task[None], reading: asyncio.Task[None] | None
) -> BaseException | None:
    """Cancels both; returns what the screen raised, if it stopped by itself
    (it only stops when cancelled)."""
    stopped = (
        listening.exception()
        if listening.done() and not listening.cancelled()
        else None
    )
    tasks = [task for task in (listening, reading) if task is not None]
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    return stopped


def _ms(values: Sequence[float]) -> str:
    if not values:
        return "no reads"
    return (
        f"{len(values)} reads, p50 {percentile(values, 50):.0f} ms, "
        f"p95 {percentile(values, 95):.0f} ms"
    )


def _utc(moment: datetime, *, up: bool = False) -> str:
    """To the second, down, or up for the end of a window: an alarm received
    in the run's last second stays inside it."""
    whole = moment.replace(microsecond=0)
    if up and whole < moment:
        whole += timedelta(seconds=1)
    return whole.isoformat().replace("+00:00", "Z")


def sent_report(result: Sent) -> list[str]:
    lines = [
        f"run {result.run_id}: {_utc(result.since)} to {_utc(result.until, up=True)}, "
        f"cameras {', '.join(result.cameras)}",
        f"events sent: {result.events}, each acknowledged by the broker; "
        f"at most {result.behind:.1f} s behind the plan",
        f"alarms on the operator screen: {result.on_screen} of {result.alarms}"
        + (
            f" (the socket reconnected {result.reconnects} times)"
            if result.reconnects
            else ""
        ),
        f"feed, as the screen reads it (with TLS and proxies): {_ms(result.feed_ms)}",
        f"card, as the screen reads it: {_ms(result.card_ms)}",
    ]
    problems = result.problems()
    lines.append(
        f"not as expected: {'; '.join(problems)}" if problems else "all as expected"
    )
    lines += [
        "next, on the stand (from backend/):",
        "  docker compose exec api python -m app.ops.load_drill check "
        f"--run-id {result.run_id} --events {result.events} --alarms {result.alarms} "
        f"--since {_utc(result.since)} --until {_utc(result.until, up=True)}",
        f"  docker compose logs --no-log-prefix --since {_utc(result.since)} api "
        "| docker compose exec -T api python -m app.ops.latency api",
    ]
    return lines


# 2. check


@dataclass(frozen=True)
class Checked:
    events: int
    processed: int
    rejected: int
    alarms: int
    latencies: AlarmLatencies

    @property
    def lost(self) -> int:
        return self.events - self.processed - self.rejected

    def problems(self) -> list[str]:
        found = []
        if self.lost:
            found.append(f"{self.lost} events lost")
        if self.rejected:
            found.append(f"{self.rejected} events rejected")
        if self.latencies.received != self.alarms:
            found.append(
                f"{self.latencies.received} alarms in the window, "
                f"the run made {self.alarms}"
            )
        return found + self.latencies.problems()


# The longest IN list per query.
CHUNK = 1000


async def check_run(
    session: AsyncSession,
    *,
    run_id: str,
    events: int,
    alarms: int,
    since: datetime,
    until: datetime,
) -> Checked:
    ids = [event_id(run_id, number) for number in range(events)]
    processed: set[uuid.UUID] = set()
    rejected: set[str] = set()
    for start in range(0, len(ids), CHUNK):
        part = ids[start : start + CHUNK]
        processed.update(
            await session.scalars(
                select(ProcessedEvent.event_id).where(ProcessedEvent.event_id.in_(part))
            )
        )
        # A rejected event keeps its payload only if it could be read; one
        # that could not is not ours to name, and counts as lost. By event,
        # not by row: a redelivered rejection (lost PUBACK) adds another row.
        named = DeadLetter.raw_payload["event_id"].astext
        rejected.update(
            await session.scalars(
                select(named).distinct().where(named.in_([str(i) for i in part]))
            )
        )
    # So lost is never below 0, and one count never hides another.
    rejected -= {str(i) for i in processed}
    latencies = await alarm_latencies(session, since=since, until=until)
    return Checked(
        events=events,
        processed=len(processed),
        rejected=len(rejected),
        alarms=alarms,
        latencies=latencies,
    )


async def measure_run(settings: Settings, **run: Any) -> Checked:
    engine = build_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            return await check_run(session, **run)
    finally:
        await engine.dispose()


def check_report(result: Checked) -> list[str]:
    lines = [
        f"events of the run: {result.events}; processed {result.processed}, "
        f"rejected {result.rejected}, lost {result.lost}",
        f"alarms the run made: {result.alarms}",
    ]
    # Its last line is its own verdict on latency only.
    lines += alarm_report(result.latencies, role=Role.OPERATOR)[:-1]
    problems = result.problems()
    lines.append(f"target not met: {'; '.join(problems)}" if problems else "target met")
    return lines


# The command


def _utc_arg(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"no time zone in {value!r} (add Z)")
    return moment.astimezone(UTC)


def _secret(name: str, prompt: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    if not sys.stdin.isatty():
        raise DrillFailed(f"{name} is not set")
    return getpass.getpass(prompt)


def _positive(value: str) -> float:
    number = float(value)
    if not number > 0:
        raise argparse.ArgumentTypeError("must be above 0")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ops.load_drill")
    commands = parser.add_subparsers(dest="command", required=True)

    sending = commands.add_parser("send", help="run the drill against a stand")
    sending.add_argument("--host", required=True, help="STAND_HOST")
    sending.add_argument("--https-port", type=int, default=443)
    sending.add_argument("--mqtt-port", type=int, default=8883)
    sending.add_argument(
        "--mqtt-ca", type=Path, required=True, help="the broker's ca.crt"
    )
    sending.add_argument(
        "--https-ca", type=Path, help="stand-root.crt (default: the system's)"
    )
    sending.add_argument("--mqtt-login", required=True, help="the ML login")
    sending.add_argument("--operator", required=True, help="an operator's login")
    sending.add_argument(
        "--camera",
        action="append",
        default=[],
        help=f"camera code, repeatable (default: the first {CAMERAS} enabled)",
    )
    sending.add_argument("--minutes", type=_positive, default=30.0)
    sending.add_argument(
        "--every",
        type=_positive,
        default=EVERY,
        help="seconds between a camera's incidents",
    )
    sending.add_argument(
        "--repeat-window",
        type=_positive,
        default=REPEAT_WINDOW.total_seconds(),
        help="the stand's REPEAT_WINDOW_SECONDS, if not the default",
    )

    checking = commands.add_parser("check", help="check a run in the database")
    checking.add_argument("--run-id", required=True)
    checking.add_argument("--events", type=int, required=True)
    checking.add_argument("--alarms", type=int, required=True)
    checking.add_argument("--since", type=_utc_arg, required=True)
    checking.add_argument("--until", type=_utc_arg, required=True)

    args = parser.parse_args(argv)
    if args.command == "send":
        return _send(args)

    if args.until <= args.since:
        parser.error("--until must be after --since")
    if args.events < 0 or args.alarms < 0:
        parser.error("--events and --alarms cannot be negative")
    try:
        result = asyncio.run(
            measure_run(
                get_settings(),
                run_id=args.run_id,
                events=args.events,
                alarms=args.alarms,
                since=args.since,
                until=args.until,
            )
        )
    except (DBAPIError, OSError) as error:
        # stderr: the report is often sent to a file.
        print(
            f"load drill: the database cannot be used ({describe(error)})",
            file=sys.stderr,
        )
        return 2
    print("\n".join(check_report(result)))
    return 1 if result.problems() else 0


def _send(args: argparse.Namespace) -> int:
    stand = Stand(
        host=args.host,
        https_port=args.https_port,
        mqtt_port=args.mqtt_port,
        mqtt_ca=args.mqtt_ca,
        https_ca=args.https_ca,
    )
    try:
        logins = Logins(
            mqtt_login=args.mqtt_login,
            mqtt_password=_secret("DRILL_MQTT_PASSWORD", "ML (MQTT) password: "),
            operator=args.operator,
            operator_password=_secret("DRILL_OPERATOR_PASSWORD", "operator password: "),
        )
        result = asyncio.run(
            send(
                stand,
                logins,
                codes=args.camera,
                seconds=args.minutes * 60,
                every=args.every,
                run_id=secrets.token_hex(4),
                repeat_window=timedelta(seconds=args.repeat_window),
            )
        )
    except (ValueError, DrillFailed) as error:  # ValueError: the plan, e.g. too often
        # stderr: the report is often sent to a file.
        print(f"load drill: {error}", file=sys.stderr)
        return 2
    except (OSError, httpx.HTTPError, aiomqtt.MqttError, WebSocketException) as error:
        # stderr: the report is often sent to a file.
        print(
            f"load drill: the stand cannot be used ({type(error).__name__}: {error})",
            file=sys.stderr,
        )
        return 2
    print("\n".join(sent_report(result)))
    return 1 if result.problems() else 0


if __name__ == "__main__":
    sys.exit(main())
