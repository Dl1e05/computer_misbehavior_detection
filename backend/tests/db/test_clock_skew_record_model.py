"""The clock_skew_records table (SRS §6.6, BE-FR-29)."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import ClockSkewRecord

RECEIVED = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
EVENT_ID = uuid.UUID("0b6f5c1e-2d3a-4f5b-8c9d-1e2f3a4b5c6d")


def make_record(
    camera_id: uuid.UUID, *, skew: timedelta, event_id: uuid.UUID = EVENT_ID
) -> ClockSkewRecord:
    return ClockSkewRecord(
        camera_id=camera_id,
        event_id=event_id,
        occurred_at=RECEIVED - skew,
        received_at=RECEIVED,
    )


@pytest.mark.parametrize(
    ("skew", "seconds"),
    [
        (timedelta(seconds=3, milliseconds=250), 3.25),  # ML's clock behind
        (timedelta(seconds=-4, milliseconds=-500), -4.5),  # ML's clock ahead
        (timedelta(hours=2, microseconds=1), 7200.000001),
    ],
)
async def test_skew_is_computed_from_the_two_times(
    db_session: AsyncSession, camera_id: uuid.UUID, skew: timedelta, seconds: float
) -> None:
    record = make_record(camera_id, skew=skew)
    db_session.add(record)
    await db_session.flush()
    record_id = record.id
    db_session.expire_all()

    stored = await db_session.get(ClockSkewRecord, record_id)

    assert stored is not None
    assert stored.skew_seconds == seconds
    assert stored.occurred_at == RECEIVED - skew


async def test_skew_cannot_be_written(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # Computed by the database only: it always matches the two times.
    with pytest.raises(DBAPIError, match="skew_seconds"):
        await db_session.execute(
            text(
                "INSERT INTO clock_skew_records "
                "(camera_id, event_id, occurred_at, received_at, skew_seconds) "
                "VALUES (:camera, gen_random_uuid(), now(), now(), 99)"
            ),
            {"camera": camera_id},
        )


async def test_one_record_per_event(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add(make_record(camera_id, skew=timedelta(seconds=3)))
    await db_session.flush()
    db_session.add(make_record(camera_id, skew=timedelta(seconds=5)))

    with pytest.raises(IntegrityError, match="uq_clock_skew_records_event_id"):
        await db_session.flush()


async def test_camera_must_exist(db_session: AsyncSession) -> None:
    db_session.add(make_record(uuid.uuid4(), skew=timedelta(seconds=3)))

    with pytest.raises(IntegrityError, match="fk_clock_skew_records_camera_id"):
        await db_session.flush()


async def test_the_app_cannot_change_a_record(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # db_session uses the app's limited login.
    db_session.add(make_record(camera_id, skew=timedelta(seconds=3)))
    await db_session.flush()

    with pytest.raises(DBAPIError, match="permission denied for table clock_skew"):
        await db_session.execute(
            text("UPDATE clock_skew_records SET received_at = now()")
        )


async def test_the_app_can_remove_old_records(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    # Retention (OQ-17) will delete old records.
    db_session.add(make_record(camera_id, skew=timedelta(seconds=3)))
    await db_session.flush()

    await db_session.execute(text("DELETE FROM clock_skew_records"))
