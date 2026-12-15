"""Retention: deleting rows past their period (OQ-17)."""

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config import Settings
from app.db.models import (
    AuthSession,
    Camera,
    ClockSkewRecord,
    DeadLetter,
    Notification,
    ProcessedEvent,
    User,
)
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.domain.incident import Role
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
)
TABLES = [
    "processed_events",
    "dead_letters",
    "clock_skew_records",
    "notifications",
    "auth_sessions",
]
MODELS: dict[str, type[Any]] = {
    "processed_events": ProcessedEvent,
    "dead_letters": DeadLetter,
    "clock_skew_records": ClockSkewRecord,
    "notifications": Notification,
    "auth_sessions": AuthSession,
}

# Adds one row of the table with the given time; returns nothing.
AddRow = Callable[[str, datetime], Awaitable[None]]


@pytest.fixture
def add_row(db_session: AsyncSession) -> AddRow:
    camera: Camera | None = None
    user: User | None = None

    async def add(table: str, at: datetime) -> None:
        nonlocal camera, user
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
            if camera is None:
                camera = Camera(
                    code="cam-01",
                    name="Camera 1",
                    source_type=CameraSourceType.RTSP,
                    source_ref="rtsp://media-server/cam-01",
                )
                db_session.add(camera)
                await db_session.flush()
            db_session.add(
                ClockSkewRecord(
                    camera_id=camera.id,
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


def test_rules_come_from_the_settings(db_settings: Settings) -> None:
    settings = db_settings.model_copy(
        update={
            "retention_processed_events_days": 1,
            "retention_dead_letters_days": 2,
            "retention_clock_skew_days": 3,
            "retention_notifications_days": 4,
            "retention_sessions_days": 5,
        }
    )

    assert RetentionRules.from_settings(settings) == RULES


# A row another transaction holds


@pytest.fixture
async def committed(migrated_db: Settings) -> AsyncIterator[Settings]:
    # Rows committed for real, so a second connection can lock them.
    yield migrated_db
    owner = create_async_engine(migrated_db.migration_database_url)
    try:
        async with owner.begin() as connection:
            await connection.execute(text("TRUNCATE notifications, users CASCADE"))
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
