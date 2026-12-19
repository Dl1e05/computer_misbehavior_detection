"""The latency reports of the acceptance runs (BE-NFR-03, BE-NFR-04), from the shell:

    python -m app.ops.latency alarms --since 2026-12-19T10:00:00Z [--until ...]
    python -m app.ops.latency api < api.log

On the stand, after a test run (an operator screen open the whole time):

    docker compose exec api python -m app.ops.latency alarms --since <start>
    docker compose logs --no-log-prefix api \\
        | docker compose exec -T api python -m app.ops.latency api

What is measured: services.latency. Prints counts, p50, p95 and max, never
an incident's content. Exits 0 when the target is met, 1 when it is not
(or too little was measured), 2 when the database cannot be used.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from datetime import UTC, datetime

from sqlalchemy.exc import DBAPIError

from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.session import build_engine, create_session_factory
from app.domain.incident import Role
from app.services.latency import (
    ALARM_P95_TARGET,
    API_P95_TARGET_MS,
    MIN_ALARMS,
    WATCHED,
    AlarmLatencies,
    ApiTimings,
    alarm_latencies,
    api_timings,
    percentile,
)


def _spread(values: Sequence[float], unit: str, digits: int) -> str:
    if not values:
        return "nothing measured"
    return ", ".join(
        f"{name} {value:.{digits}f} {unit}"
        for name, value in (
            ("p50", percentile(values, 50)),
            ("p95", percentile(values, 95)),
            ("max", max(values)),
        )
    )


def alarm_report(result: AlarmLatencies, *, role: Role) -> list[str]:
    types = ", ".join(
        f"{incident_type.value} {count}"
        for incident_type, count in sorted(result.by_type.items())
    )
    lines = [
        f"alarms received: {result.received}" + (f" ({types})" if types else ""),
        f"sent to {role.value} screens: {len(result.seconds)}; "
        f"not sent (no {role.value} screen connected): {result.not_sent}",
        "receipt to realtime send: "
        f"{_spread(result.seconds, 's', 3)} "
        f"(target: p95 at most {ALARM_P95_TARGET.total_seconds():g} s "
        f"over at least {MIN_ALARMS} alarms)",
    ]
    return lines + _verdict(result.problems())


def api_report(result: ApiTimings) -> list[str]:
    lines = []
    for route, name in WATCHED.items():
        values = result.ms.get(route, [])
        refused = result.not_ok[route]
        lines.append(
            f"{name} ({route}): {len(values)} answered, {_spread(values, 'ms', 0)}"
            + (f"; {refused} refused or failed, not timed" if refused else "")
        )
    lines.append(f"(target: p95 at most {API_P95_TARGET_MS:g} ms)")
    return lines + _verdict(result.problems())


def _verdict(problems: list[str]) -> list[str]:
    if not problems:
        return ["target met"]
    return [f"target not met: {'; '.join(problems)}"]


def _utc(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"no time zone in {value!r} (add Z)")
    return moment.astimezone(UTC)


async def measure_alarms(
    settings: Settings, *, since: datetime, until: datetime, role: Role
) -> AlarmLatencies:
    engine = build_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            return await alarm_latencies(session, since=since, until=until, role=role)
    finally:
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ops.latency")
    commands = parser.add_subparsers(dest="command", required=True)
    alarms = commands.add_parser(
        "alarms", help="receipt to realtime send of the alarms (BE-NFR-03)"
    )
    alarms.add_argument(
        "--since", type=_utc, required=True, help="start of the run, e.g. ...T10:00Z"
    )
    alarms.add_argument("--until", type=_utc, help="end of the run (default: now)")
    alarms.add_argument(
        "--role",
        type=Role,
        default=Role.OPERATOR,
        choices=[Role.OPERATOR, Role.HEAD_OF_SECURITY],
        help="whose screen (default: OPERATOR)",
    )
    commands.add_parser(
        "api", help="feed and card timings from the API log on stdin (BE-NFR-04)"
    )
    args = parser.parse_args(argv)

    if args.command == "api":
        timings = api_timings(sys.stdin)
        print("\n".join(api_report(timings)))
        return 1 if timings.problems() else 0

    until = args.until or datetime.now(UTC)
    if until <= args.since:
        parser.error("--until must be after --since")
    try:
        result = asyncio.run(
            measure_alarms(
                get_settings(), since=args.since, until=until, role=args.role
            )
        )
    except (DBAPIError, OSError) as error:
        # stderr: the report is often sent to a file.
        print(
            f"latency: the database cannot be used ({describe(error)})", file=sys.stderr
        )
        return 2
    print("\n".join(alarm_report(result, role=args.role)))
    return 1 if result.problems() else 0


if __name__ == "__main__":
    sys.exit(main())
