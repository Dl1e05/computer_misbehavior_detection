"""The acceptance protocol of one test (SRS §17.3), as far as BE knows it:

    python -m app.ops.acceptance_record --test-id T-INC-01 \\
        --since 2026-12-19T10:00:00Z --until 2026-12-19T10:05:00Z [--tester "..."]

On the stand, into a file:

    docker compose exec -T api python -m app.ops.acceptance_record \\
        --test-id T-INC-01 --since ... --until ... > T-INC-01.md

Prints Markdown: every §17.3 field BE can fill from its database and its
own build for the test window, and "fill in" for the rest (ML versions,
weights, hardware, input video, the verdict). IDs, codes, counts and
times only: no faces, no persons, no free text from operators. Exits 0,
or 2 when the database cannot be used.
"""

import argparse
import asyncio
import importlib.metadata
import os
import platform
import re
import sys
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import fastapi
import sqlalchemy
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute
from sqlalchemy.sql import ColumnElement

from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.models import (
    AnalyticsNode,
    AuditEntry,
    Camera,
    Clip,
    ClockSkewRecord,
    DeadLetter,
    Identification,
    Incident,
    Notification,
    ParticipantEmbedding,
)
from app.db.schema import SCHEMA_REVISION
from app.db.session import build_engine, create_session_factory
from app.domain.notification import NotificationKind

DISTRIBUTION = "computer_misbehavior_detection_backend"
TEST_ID = re.compile(r"T-[A-Z]+-\d{2}")
# Rows shown in full; the counts cover every one.
SHOWN = 50
SHOWN_AUDIT_IDS = 20
FILL_IN = "_fill in_"


def cell(value: object) -> str:
    """Safe in a Markdown table cell: ML's strings are its own text."""
    shown = re.sub(r"\s+", " ", str(value)).strip()
    return shown.replace("\\", "\\\\").replace("|", "\\|").replace("`", "'")


def utc(moment: datetime | None) -> str:
    if moment is None:
        return "-"
    return (
        moment.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    )


def counts(found: dict[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in sorted(found.items()))


@dataclass(frozen=True)
class IncidentRow:
    id: uuid.UUID
    incident_type: str
    status: str
    camera: str
    occurred_at: datetime
    received_at: datetime
    alarm_received_at: datetime | None
    realtime_sent_at: datetime | None
    # Status -> when it was entered, for those it was.
    changes: dict[str, datetime]
    clip_id: uuid.UUID | None
    clip_state: str


@dataclass
class Record:
    since: datetime
    until: datetime
    migration: str | None = None
    postgres: str | None = None
    pgvector: str | None = None
    incidents: list[IncidentRow] = field(default_factory=list)
    incident_count: int = 0
    statuses: dict[str, int] = field(default_factory=dict)
    cameras: list[str] = field(default_factory=list)
    event_models: list[str] = field(default_factory=list)
    embedding_models: list[str] = field(default_factory=list)
    node_models: list[str] = field(default_factory=list)
    dead_letters: dict[str, int] = field(default_factory=dict)
    # Notification rows: one per message and role it was sent to.
    messages: dict[str, int] = field(default_factory=dict)
    messages_delivered: int = 0
    skew_count: int = 0
    skew_largest: float | None = None
    skew_camera: str | None = None
    audit: dict[str, int] = field(default_factory=dict)
    audit_ids: list[uuid.UUID] = field(default_factory=list)
    face_vectors: int = 0
    identifications: dict[str, int] = field(default_factory=dict)


def within(
    column: InstrumentedAttribute[datetime], since: datetime, until: datetime
) -> ColumnElement[bool]:
    """In the test window: from since, up to but not including until."""
    return (column >= since) & (column < until)


async def collect(session: AsyncSession, since: datetime, until: datetime) -> Record:
    record = Record(since=since, until=until)
    record.migration = await session.scalar(
        text("SELECT version_num FROM alembic_version")
    )
    record.postgres = await session.scalar(text("SHOW server_version"))
    record.pgvector = await session.scalar(
        text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
    )

    sent = (
        select(
            Notification.incident_id,
            func.min(Notification.delivered_at).label("sent_at"),
        )
        .where(Notification.kind == NotificationKind.ALARM)
        .group_by(Notification.incident_id)
        .subquery()
    )
    rows = await session.execute(
        select(Incident, Camera.code, sent.c.sent_at, Clip.id, Clip.state)
        .join(Camera, Camera.id == Incident.camera_id)
        .outerjoin(sent, sent.c.incident_id == Incident.id)
        .outerjoin(Clip, Clip.incident_id == Incident.id)
        .where(within(Incident.created_received_at, since, until))
        .order_by(Incident.created_received_at, Incident.id)
    )
    cameras: set[str] = set()
    models: set[str] = set()
    statuses: dict[str, int] = {}
    for incident, code, sent_at, clip_id, clip_state in rows:
        record.incident_count += 1
        cameras.add(code)
        models.add(incident.model_version)
        statuses[incident.status.value] = statuses.get(incident.status.value, 0) + 1
        if len(record.incidents) < SHOWN:
            record.incidents.append(
                IncidentRow(
                    id=incident.id,
                    incident_type=incident.incident_type.value,
                    status=incident.status.value,
                    camera=code,
                    occurred_at=incident.occurred_at,
                    received_at=incident.created_received_at,
                    alarm_received_at=incident.alarm_received_at,
                    realtime_sent_at=sent_at,
                    changes={
                        name: moment
                        for name, moment in (
                            ("IN_PROGRESS", incident.in_progress_at),
                            ("CONFIRMED", incident.confirmed_at),
                            ("FALSE_ALARM", incident.rejected_at),
                            ("CLOSED", incident.closed_at),
                        )
                        if moment is not None
                    },
                    clip_id=clip_id,
                    clip_state=(
                        clip_state.value if clip_state else incident.clip_state.value
                    ),
                )
            )
    record.statuses = statuses
    record.cameras = sorted(cameras)
    record.event_models = sorted(models)

    record.embedding_models = sorted(
        await session.scalars(
            select(ParticipantEmbedding.embedding_model_version)
            .where(within(ParticipantEmbedding.created_at, since, until))
            .distinct()
        )
    )
    record.face_vectors = (
        await session.scalar(
            select(func.count()).where(
                within(ParticipantEmbedding.created_at, since, until)
            )
        )
        or 0
    )
    record.node_models = sorted(
        model
        for model in await session.scalars(
            select(AnalyticsNode.model_version).distinct()
        )
        if model is not None
    )
    record.dead_letters = dict(
        (code, count)
        for code, count in await session.execute(
            select(DeadLetter.failure_code, func.count())
            .where(within(DeadLetter.received_at, since, until))
            .group_by(DeadLetter.failure_code)
        )
    )
    messages = await session.execute(
        select(
            Notification.payload_ref,
            func.count(),
            func.count(Notification.delivered_at),
        )
        .where(within(Notification.created_at, since, until))
        .group_by(Notification.payload_ref)
    )
    for ref, count, delivered in messages:
        record.messages[ref] = count
        record.messages_delivered += delivered
    skews = await session.execute(
        select(func.abs(ClockSkewRecord.skew_seconds), Camera.code)
        .join(Camera, Camera.id == ClockSkewRecord.camera_id)
        .where(within(ClockSkewRecord.received_at, since, until))
        .order_by(func.abs(ClockSkewRecord.skew_seconds).desc())
    )
    for skew, code in skews:
        if record.skew_largest is None:
            record.skew_largest, record.skew_camera = float(skew), code
        record.skew_count += 1
    audit_window = within(AuditEntry.occurred_at, since, until)
    record.audit = {
        f"{action} {result.value}": count
        for action, result, count in await session.execute(
            select(AuditEntry.action, AuditEntry.result, func.count())
            .where(audit_window)
            .group_by(AuditEntry.action, AuditEntry.result)
        )
    }
    record.audit_ids = list(
        await session.scalars(
            select(AuditEntry.id)
            .where(audit_window)
            .order_by(AuditEntry.occurred_at, AuditEntry.id)
            .limit(SHOWN_AUDIT_IDS)
        )
    )
    record.identifications = {
        status.value: count
        for status, count in await session.execute(
            select(Identification.status, func.count())
            .where(within(Identification.created_at, since, until))
            .group_by(Identification.status)
        )
    }
    return record


def software() -> str:
    try:
        backend = importlib.metadata.version(DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        backend = "unknown"
    return (
        f"BE {backend}; Python {platform.python_version()}; "
        f"FastAPI {fastapi.__version__}; SQLAlchemy {sqlalchemy.__version__}"
    )


def render(
    record: Record, *, test_id: str, tester: str | None, build: str
) -> list[str]:
    window = f"{utc(record.since)} to {utc(record.until)} (UTC)"
    migration = record.migration or "none"
    if migration != SCHEMA_REVISION:
        migration += f" (this code expects {SCHEMA_REVISION})"
    models = [
        f"from events: {', '.join(record.event_models) or 'none'}",
        f"face vectors: {', '.join(record.embedding_models) or 'none'}",
        f"ML nodes report: {', '.join(record.node_models) or 'none'}",
    ]
    result = [
        f"incidents {record.incident_count}"
        + (f" ({counts(record.statuses)})" if record.statuses else ""),
        "dead letters "
        + (counts(record.dead_letters) if record.dead_letters else "none"),
        f"realtime messages, one per role sent to: {sum(record.messages.values())}, "
        f"{record.messages_delivered} delivered to a screen of that role"
        + (f" ({counts(record.messages)})" if record.messages else ""),
    ]
    skew = (
        f"{record.skew_count} events over the warning limit, largest "
        f"{record.skew_largest:.3f} s ({record.skew_camera})"
        if record.skew_largest is not None
        else "no event over the warning limit"
    )
    fields = [
        ("Test ID", test_id),
        ("Date and time", window),
        ("Tester", tester or FILL_IN),
        ("BE build", f"build {build}; migration {migration}"),
        (
            "Software versions",
            f"{software()}; PostgreSQL {record.postgres or '?'}; "
            f"pgvector {record.pgvector or 'not installed'}; "
            f"FE, ML pipeline, media server, MQTT broker: {FILL_IN}",
        ),
        (
            "Model versions",
            "; ".join(models) + f"; YOLO26, Pose, ByteTrack, InsightFace: {FILL_IN}",
        ),
        ("Weights", f"{FILL_IN} (ML team)"),
        ("Hardware", f"{FILL_IN} (ML team)"),
        ("Input video", FILL_IN),
        ("Camera source IDs", ", ".join(record.cameras) or "none"),
        ("Expected BE result", f"{FILL_IN} from SRS §17.2 ({test_id})"),
        ("Actual BE result", "; ".join(result)),
        (
            "Timestamps",
            "per incident below; FE display time: " + FILL_IN,
        ),
        (
            "Clock source and skew",
            f"BE: the stand host's clock; {skew}; ML node clocks: {FILL_IN}",
        ),
        (
            "Audit link",
            f"{sum(record.audit.values())} entries"
            + (f" ({counts(record.audit)})" if record.audit else "")
            + "; query and first IDs below",
        ),
        ("Clip reference", "per incident below"),
        ("Result", f"{FILL_IN}: pass or fail, with deviation notes"),
        (
            "Personal data note",
            f"face vectors received {record.face_vectors}; identifications "
            + (counts(record.identifications) if record.identifications else "none")
            + f"; source of the face data and that it is permitted: {FILL_IN}",
        ),
    ]
    lines = [
        f"# Acceptance record {cell(test_id)}",
        "",
        "| Field | Value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {cell(value)} |" for name, value in fields]

    lines += ["", "## Incidents", ""]
    if not record.incidents:
        lines.append("None in the window.")
    else:
        lines += [
            "| Incident | Type | Status | Camera | occurred_at | received_at "
            "| Alarm received | Realtime sent | Status changes | Clip |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in record.incidents:
            changes = ", ".join(f"{name} {utc(at)}" for name, at in row.changes.items())
            clip = f"{row.clip_id} {row.clip_state}" if row.clip_id else row.clip_state
            lines.append(
                "| "
                + " | ".join(
                    cell(value)
                    for value in (
                        row.id,
                        row.incident_type,
                        row.status,
                        row.camera,
                        utc(row.occurred_at),
                        utc(row.received_at),
                        utc(row.alarm_received_at),
                        utc(row.realtime_sent_at),
                        changes or "-",
                        clip,
                    )
                )
                + " |"
            )
        if record.incident_count > len(record.incidents):
            lines += [
                "",
                f"The first {len(record.incidents)} of {record.incident_count}.",
            ]

    lines += [
        "",
        "## Audit",
        "",
        "```sql",
        "SELECT id, occurred_at, actor_role, action, object_type, object_id, result",
        "FROM audit_entries",
        f"WHERE occurred_at >= '{utc(record.since)}' "
        f"AND occurred_at < '{utc(record.until)}'",
        "ORDER BY occurred_at, id;",
        "```",
        "",
    ]
    if record.audit_ids:
        shown = ", ".join(str(found) for found in record.audit_ids)
        lines.append(f"First IDs: {shown}")
    else:
        lines.append("No entries in the window.")
    return lines


async def run(settings: Settings, since: datetime, until: datetime) -> Record:
    engine = build_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            return await collect(session, since, until)
    finally:
        await engine.dispose()


def _utc_arg(value: str) -> datetime:
    moment = datetime.fromisoformat(value)
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError(f"no time zone in {value!r} (add Z)")
    return moment.astimezone(UTC)


def _test_id(value: str) -> str:
    if not TEST_ID.fullmatch(value):
        raise argparse.ArgumentTypeError(f"not a test ID like T-INC-01: {value!r}")
    return value


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.ops.acceptance_record")
    parser.add_argument("--test-id", type=_test_id, required=True)
    parser.add_argument("--since", type=_utc_arg, required=True)
    parser.add_argument("--until", type=_utc_arg, required=True)
    parser.add_argument("--tester", help="who ran the test")
    args = parser.parse_args(argv)
    if args.until <= args.since:
        parser.error("--until must be after --since")
    try:
        record = asyncio.run(run(get_settings(), args.since, args.until))
    except (DBAPIError, OSError) as error:
        # stderr: the report is often sent to a file.
        print(
            f"acceptance record: the database cannot be used ({describe(error)})",
            file=sys.stderr,
        )
        return 2
    build = os.environ.get("BE_BUILD") or "unknown"
    print(
        "\n".join(render(record, test_id=args.test_id, tester=args.tester, build=build))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
