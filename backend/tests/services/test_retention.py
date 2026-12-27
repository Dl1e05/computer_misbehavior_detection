"""Retention: deleting rows past their period (OQ-17)."""

import asyncio
import hashlib
import itertools
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config import Settings
from app.db.models import (
    AuditEntry,
    AuthSession,
    Camera,
    ClockSkewRecord,
    DeadLetter,
    Identification,
    Incident,
    Notification,
    Participant,
    ParticipantEmbedding,
    ProcessedEvent,
    User,
)
from app.db.session import build_engine, create_session_factory
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.camera import CameraSourceType
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import IdentificationStatus
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind
from app.services import retention
from app.services.retention import RetentionRules, delete_expired_rows

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
HASH = "a" * 64
# Different for every table, so a table swept with another's period is seen.
RULES = RetentionRules(
    processed_events=timedelta(days=1),
    dead_letters=timedelta(days=2),
    clock_skew_records=timedelta(days=3),
    notifications=timedelta(days=4),
    auth_sessions=timedelta(days=5),
    participant_embeddings=timedelta(days=6),
)
TABLES = [
    "processed_events",
    "dead_letters",
    "clock_skew_records",
    "notifications",
    "auth_sessions",
    "participant_embeddings",
]
MODELS: dict[str, type[Any]] = {
    "processed_events": ProcessedEvent,
    "dead_letters": DeadLetter,
    "clock_skew_records": ClockSkewRecord,
    "notifications": Notification,
    "auth_sessions": AuthSession,
    "participant_embeddings": ParticipantEmbedding,
}
VECTOR = [1.0] + [0.0] * (EMBEDDING_DIM - 1)

# Adds one row of the table with the given time; returns nothing.
AddRow = Callable[[str, datetime], Awaitable[None]]


# Adds a participant of the incident with a face vector made at the given
# time, and its identification; returns the participant's id.
AddFace = Callable[..., Awaitable[uuid.UUID]]


@pytest.fixture
def add_face(db_session: AsyncSession, incident_id: uuid.UUID) -> AddFace:
    tracks = itertools.count(1)

    async def add(
        at: datetime,
        *,
        next_attempt_at: datetime | None = None,
        status: IdentificationStatus = IdentificationStatus.NO_USABLE_FACE,
        incident: uuid.UUID = incident_id,
    ) -> uuid.UUID:
        participant = Participant(
            incident_id=incident,
            run_id="run-1",
            track_id=next(tracks),
            confidence=0.9,
            model_version="fight-1.0",
        )
        db_session.add(participant)
        await db_session.flush()
        db_session.add(
            ParticipantEmbedding(
                participant_id=participant.id,
                embedding=VECTOR,
                embedding_model_version="insightface-buffalo_l-1.0",
                created_at=at,
            )
        )
        db_session.add(
            Identification(
                incident_id=incident,
                participant_id=participant.id,
                status=status,
                next_attempt_at=next_attempt_at,
            )
        )
        await db_session.flush()
        return participant.id

    return add


@pytest.fixture
def add_row(
    db_session: AsyncSession, camera_id: uuid.UUID, add_face: AddFace
) -> AddRow:
    user: User | None = None

    async def add(table: str, at: datetime) -> None:
        nonlocal user
        if table == "processed_events":
            db_session.add(
                ProcessedEvent(
                    event_id=uuid.uuid4(),
                    payload_hash=HASH,
                    result={"outcome": "created"},
                    processed_at=at,
                )
            )
        elif table == "dead_letters":
            db_session.add(
                DeadLetter(
                    received_at=at,
                    topic="events/cam-01",
                    failure_code="MALFORMED_JSON",
                    payload_hash=HASH,
                )
            )
        elif table == "clock_skew_records":
            db_session.add(
                ClockSkewRecord(
                    camera_id=camera_id,
                    event_id=uuid.uuid4(),
                    occurred_at=at - timedelta(seconds=5),
                    received_at=at,
                )
            )
        elif table == "notifications":
            db_session.add(
                Notification(
                    kind=NotificationKind.CAMERA_STATUS,
                    target_role=Role.OPERATOR,
                    payload_ref="notifications/payload-1",
                    created_at=at,
                )
            )
        elif table == "participant_embeddings":
            # Its search has ended.
            await add_face(at)
        else:
            # An expired session: its end is the given time.
            user = user or await add_user(db_session)
            db_session.add(
                new_session(user, created_at=at - timedelta(hours=8), expires_at=at)
            )
        await db_session.flush()

    return add


async def add_user(session: AsyncSession) -> User:
    user = User(login="alice", password_hash="not-a-real-hash", role=Role.OPERATOR)
    session.add(user)
    await session.flush()
    return user


def new_session(user: User, **values: Any) -> AuthSession:
    values.setdefault("expires_at", NOW + timedelta(hours=8))
    token = hashlib.sha256(uuid.uuid4().bytes).hexdigest()
    return AuthSession(user_id=user.id, token_hash=token, **values)


async def count(session: AsyncSession, table: str) -> int:
    statement = select(func.count()).select_from(MODELS[table])
    return await session.scalar(statement) or 0


def period(table: str) -> timedelta:
    value: timedelta = getattr(RULES, table)
    return value


@pytest.mark.parametrize("table", TABLES)
async def test_rows_older_than_their_period_are_deleted(
    db_session: AsyncSession, add_row: AddRow, table: str
) -> None:
    await add_row(table, NOW - period(table) - timedelta(seconds=1))

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted[table] == 1
    assert await count(db_session, table) == 0


@pytest.mark.parametrize("table", TABLES)
async def test_rows_within_their_period_are_kept(
    db_session: AsyncSession, add_row: AddRow, table: str
) -> None:
    # Exactly at the limit is not older than it.
    await add_row(table, NOW - period(table))
    await add_row(table, NOW - timedelta(hours=1))
    before = await count(db_session, table)

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted[table] == 0
    assert await count(db_session, table) == before


async def test_every_swept_table_is_counted(db_session: AsyncSession) -> None:
    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted == dict.fromkeys(TABLES, 0)
    assert (result.total, result.more) == (0, False)


async def test_result_adds_up_the_tables(
    db_session: AsyncSession, add_row: AddRow
) -> None:
    for table in ("dead_letters", "notifications"):
        await add_row(table, NOW - timedelta(days=30))
    await add_row("dead_letters", NOW - timedelta(days=30))

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["dead_letters"] == 2
    assert result.deleted["notifications"] == 1
    assert result.total == 3


# Sessions end by expiry or by logout.


async def test_a_session_logged_out_long_ago_is_deleted(
    db_session: AsyncSession,
) -> None:
    # Its expiry is still ahead; its logout is what counts.
    user = await add_user(db_session)
    db_session.add(
        new_session(
            user,
            created_at=NOW - timedelta(days=10),
            revoked_at=NOW - timedelta(days=5, seconds=1),
            expires_at=NOW + timedelta(days=1),
        )
    )
    await db_session.flush()

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["auth_sessions"] == 1


@pytest.mark.parametrize(
    "revoked_ago", [None, timedelta(days=5), timedelta(hours=1)], ids=str
)
async def test_a_session_that_ended_recently_or_runs_is_kept(
    db_session: AsyncSession, revoked_ago: timedelta | None
) -> None:
    user = await add_user(db_session)
    db_session.add(
        new_session(
            user,
            created_at=NOW - timedelta(days=10),
            revoked_at=None if revoked_ago is None else NOW - revoked_ago,
            expires_at=NOW + timedelta(days=1),
        )
    )
    await db_session.flush()

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["auth_sessions"] == 0


async def test_a_session_expired_long_ago_is_deleted_though_never_logged_out(
    db_session: AsyncSession,
) -> None:
    user = await add_user(db_session)
    db_session.add(
        new_session(
            user,
            created_at=NOW - timedelta(days=10),
            expires_at=NOW - timedelta(days=5, seconds=1),
        )
    )
    await db_session.flush()

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["auth_sessions"] == 1


# Batches


async def test_a_full_batch_asks_for_more(
    db_session: AsyncSession, add_row: AddRow, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention, "BATCH", 2)
    for _ in range(3):
        await add_row("dead_letters", NOW - timedelta(days=30))

    first = await delete_expired_rows(db_session, RULES, now=NOW)
    second = await delete_expired_rows(db_session, RULES, now=NOW)

    assert (first.deleted["dead_letters"], first.more) == (2, True)
    assert (second.deleted["dead_letters"], second.more) == (1, False)
    assert await count(db_session, "dead_letters") == 0


@pytest.mark.parametrize("table", TABLES)
async def test_each_table_is_batched(
    db_session: AsyncSession,
    add_row: AddRow,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
) -> None:
    monkeypatch.setattr(retention, "BATCH", 1)
    await add_row(table, NOW - timedelta(days=30))
    await add_row(table, NOW - timedelta(days=30))

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert (result.deleted[table], result.more) == (1, True)


# Plan settings that make Postgres check each row against the batch query
# again (a nested-loop semi join), as it may choose by itself on some
# statistics: CI did, once.
RESCANNING_PLAN = (
    "enable_hashjoin",
    "enable_mergejoin",
    "enable_material",
    "enable_hashagg",
    "enable_sort",
    "enable_indexscan",
    "enable_bitmapscan",
    "enable_indexonlyscan",
)


@pytest.mark.parametrize("table", TABLES)
async def test_the_batch_holds_whatever_plan_postgres_picks(
    db_session: AsyncSession,
    add_row: AddRow,
    monkeypatch: pytest.MonkeyPatch,
    table: str,
) -> None:
    # Rerun for each row, a locking subquery skipped the rows just deleted
    # and handed over the next ones: three went in a batch of one.
    monkeypatch.setattr(retention, "BATCH", 1)
    for _ in range(3):
        await add_row(table, NOW - timedelta(days=30))
    for setting in RESCANNING_PLAN:
        # Until the test's transaction ends; it is rolled back.
        await db_session.execute(text(f"SET LOCAL {setting} = off"))

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert (result.deleted[table], result.more) == (1, True)
    assert await count(db_session, table) == 2


def test_rules_come_from_the_settings(db_settings: Settings) -> None:
    settings = db_settings.model_copy(
        update={
            "retention_processed_events_days": 1,
            "retention_dead_letters_days": 2,
            "retention_clock_skew_days": 3,
            "retention_notifications_days": 4,
            "retention_sessions_days": 5,
            "retention_participant_embeddings_days": 6,
        }
    )

    assert RetentionRules.from_settings(settings) == RULES


# Participants' face vectors


async def entries(session: AsyncSession) -> list[AuditEntry]:
    statement = select(AuditEntry).order_by(AuditEntry.id)
    return list(await session.scalars(statement))


async def test_a_deleted_face_vector_is_audited(
    db_session: AsyncSession, add_face: AddFace, incident_id: uuid.UUID
) -> None:
    made = NOW - timedelta(days=6, seconds=1)
    participant_id = await add_face(made)

    await delete_expired_rows(db_session, RULES, now=NOW)

    [entry] = await entries(db_session)
    assert (entry.actor_id, entry.actor_role) == (None, None)
    assert entry.action == "participant_embedding.deleted"
    assert entry.object_type is AuditObjectType.PARTICIPANT
    assert entry.object_id == str(participant_id)
    assert entry.result is AuditResult.SUCCESS
    assert entry.reason == "retention"
    assert entry.access_context == {
        "trigger": "TIMER",
        "incident_id": str(incident_id),
        "created_at": made.isoformat(),
        "retention_days": 6,
    }


async def test_the_identification_result_stays(
    db_session: AsyncSession, add_face: AddFace
) -> None:
    participant_id = await add_face(
        NOW - timedelta(days=30), status=IdentificationStatus.MODEL_VERSION_MISMATCH
    )

    await delete_expired_rows(db_session, RULES, now=NOW)

    statement = select(Identification.status).where(
        Identification.participant_id == participant_id
    )
    assert (
        await db_session.scalar(statement)
        is IdentificationStatus.MODEL_VERSION_MISMATCH
    )
    assert await db_session.get(Participant, participant_id) is not None


@pytest.mark.parametrize(
    "next_attempt",
    [timedelta(seconds=-1), timedelta(seconds=20)],
    ids=["due", "retry ahead"],
)
async def test_a_face_vector_whose_search_may_still_run_is_kept(
    db_session: AsyncSession, add_face: AddFace, next_attempt: timedelta
) -> None:
    # Deleted, the search would end as no_usable_face.
    await add_face(
        NOW - timedelta(days=30),
        next_attempt_at=NOW + next_attempt,
        status=IdentificationStatus.DATABASE_UNAVAILABLE,
    )

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["participant_embeddings"] == 0
    assert await count(db_session, "participant_embeddings") == 1
    assert await entries(db_session) == []


async def test_another_participants_search_does_not_keep_a_face_vector(
    db_session: AsyncSession, add_face: AddFace
) -> None:
    await add_face(NOW - timedelta(days=30))
    await add_face(
        NOW - timedelta(days=30),
        next_attempt_at=NOW,
        status=IdentificationStatus.PENDING,
    )

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["participant_embeddings"] == 1


async def test_nothing_is_audited_when_no_face_vector_is_due(
    db_session: AsyncSession, add_face: AddFace, add_row: AddRow
) -> None:
    await add_face(NOW - timedelta(days=6))
    await add_row("dead_letters", NOW - timedelta(days=30))

    await delete_expired_rows(db_session, RULES, now=NOW)

    assert await entries(db_session) == []


async def test_each_entry_names_its_own_incident(
    db_session: AsyncSession,
    add_face: AddFace,
    incident_id: uuid.UUID,
    camera_id: uuid.UUID,
) -> None:
    other = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=datetime(2026, 1, 2, tzinfo=UTC),
        created_received_at=datetime(2026, 1, 2, 0, 0, 1, tzinfo=UTC),
        model_version="test-model-1",
    )
    db_session.add(other)
    await db_session.flush()
    first = await add_face(NOW - timedelta(days=30))
    second = await add_face(NOW - timedelta(days=30), incident=other.id)

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert result.deleted["participant_embeddings"] == 2
    incidents = {
        entry.object_id: entry.access_context["incident_id"]
        for entry in await entries(db_session)
    }
    assert incidents == {str(first): str(incident_id), str(second): str(other.id)}


async def test_one_entry_per_deleted_face_vector_in_a_batch(
    db_session: AsyncSession, add_face: AddFace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(retention, "BATCH", 2)
    for _ in range(3):
        await add_face(NOW - timedelta(days=30))

    result = await delete_expired_rows(db_session, RULES, now=NOW)

    assert (result.deleted["participant_embeddings"], result.more) == (2, True)
    assert len(await entries(db_session)) == 2
    assert await count(db_session, "participant_embeddings") == 1


# A row another transaction holds


@pytest.fixture
async def committed(migrated_db: Settings) -> AsyncIterator[Settings]:
    # Rows committed for real, so a second connection can lock them.
    yield migrated_db
    owner = create_async_engine(migrated_db.migration_database_url)
    try:
        async with owner.begin() as connection:
            await connection.execute(
                text("TRUNCATE notifications, users, cameras, audit_entries CASCADE")
            )
    finally:
        await owner.dispose()


async def add_old_row(session: AsyncSession, table: str) -> Any:
    if table == "notifications":
        return Notification(
            kind=NotificationKind.CAMERA_STATUS,
            target_role=Role.OPERATOR,
            payload_ref="notifications/payload-1",
            created_at=NOW - timedelta(days=30),
        )
    user = await add_user(session)
    return new_session(
        user,
        created_at=NOW - timedelta(days=31),
        expires_at=NOW - timedelta(days=30),
    )


@pytest.mark.parametrize("table", ["notifications", "auth_sessions"])
async def test_a_row_held_by_another_transaction_is_skipped(
    committed: Settings, table: str
) -> None:
    # A notification being marked delivered, a session being logged out:
    # the sweep must not wait for them.
    engine = build_engine(committed)
    sessions = create_session_factory(engine)
    model = MODELS[table]
    try:
        async with sessions() as session:
            row = await add_old_row(session, table)
            session.add(row)
            await session.commit()
        async with sessions() as holder:
            await holder.execute(
                select(model).where(model.id == row.id).with_for_update()
            )
            async with sessions() as session, asyncio.timeout(5):
                result = await delete_expired_rows(session, RULES, now=NOW)
                await session.commit()
            await holder.rollback()
        assert result.deleted[table] == 0
        async with sessions() as session:
            assert await count(session, table) == 1
    finally:
        await engine.dispose()


async def test_a_running_search_keeps_its_face_vector(committed: Settings) -> None:
    # The search has taken its identification and cleared next_attempt_at,
    # not committed yet: the sweep still sees it due.
    engine = build_engine(committed)
    sessions = create_session_factory(engine)
    try:
        async with sessions() as session:
            camera = Camera(
                code="cam-01",
                name="Camera 1",
                source_type=CameraSourceType.RTSP,
                source_ref="rtsp://media-server/cam-01",
            )
            session.add(camera)
            await session.flush()
            incident = Incident(
                incident_type=IncidentType.FALL,
                severity=Severity.HIGH,
                status=IncidentStatus.NEW,
                camera_id=camera.id,
                occurred_at=NOW - timedelta(days=30),
                created_received_at=NOW - timedelta(days=30),
                model_version="test-model-1",
            )
            session.add(incident)
            await session.flush()
            participant = Participant(
                incident_id=incident.id,
                run_id="run-1",
                track_id=1,
                confidence=0.9,
                model_version="fall-1.0",
            )
            session.add(participant)
            await session.flush()
            session.add(
                ParticipantEmbedding(
                    participant_id=participant.id,
                    embedding=VECTOR,
                    embedding_model_version="insightface-buffalo_l-1.0",
                    created_at=NOW - timedelta(days=30),
                )
            )
            identification = Identification(
                incident_id=incident.id,
                participant_id=participant.id,
                next_attempt_at=NOW,
            )
            session.add(identification)
            await session.commit()
        async with sessions() as search:
            running = await search.scalar(
                select(Identification)
                .where(Identification.id == identification.id)
                .with_for_update()
            )
            assert running is not None
            running.next_attempt_at = None
            await search.flush()
            async with sessions() as session, asyncio.timeout(5):
                result = await delete_expired_rows(session, RULES, now=NOW)
                await session.commit()
            await search.rollback()
        assert result.deleted["participant_embeddings"] == 0
    finally:
        await engine.dispose()
