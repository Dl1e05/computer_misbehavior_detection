"""Two detections of one camera and type at the same moment (BE-FR-19).

Real, committed rows on two connections (removed after): the lock that puts
them in order only shows with transactions that really overlap.
"""

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import Camera, Incident, Participant
from app.db.session import build_engine, create_session_factory
from app.domain.camera import CameraSourceType
from app.mqtt.events import EventLimits
from app.services.incidents import IncidentTimings
from app.services.ingest import IngestOutcome, IngestStatus, ingest_event

RECEIVED_AT = datetime(2026, 10, 25, 9, 14, 4, tzinfo=UTC)
LIMITS = EventLimits(received_at=RECEIVED_AT, max_future=timedelta(seconds=60))
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)
TOPIC = "videoanalytics/v1/cameras/cam-race/events"
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        factory = create_session_factory(engine)
        async with factory() as session:
            session.add(
                Camera(
                    code="cam-race",
                    name="Race",
                    source_type=CameraSourceType.RTSP,
                    source_ref="rtsp://media-server/race",
                )
            )
            await session.commit()
        yield factory
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE cameras, processed_events, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


def fall(track_id: int) -> bytes:
    return detection("fall", [{"track_id": track_id, "confidence": 0.9}])


def fire() -> bytes:
    return detection("fire", [], bbox=[0.1, 0.2, 0.3, 0.4])


def detection(
    incident_type: str, participants: list[dict[str, Any]], **extra: Any
) -> bytes:
    payload: dict[str, Any] = {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": "cam-race",
        "occurred_at": "2026-10-25T09:14:03.217Z",
        "incident_type": incident_type,
        "run_id": "run-1",
        "model_version": f"{incident_type}-1.0",
        "participants": participants,
    } | extra
    return json.dumps(payload).encode()


def incident_of(outcome: IngestOutcome) -> str:
    assert outcome.result is not None
    incident_id: str = outcome.result["incident_id"]
    return incident_id


async def ingest(session: AsyncSession, raw: bytes) -> IngestOutcome:
    return await ingest_event(session, raw, topic=TOPIC, limits=LIMITS, timings=TIMINGS)


async def test_second_waits_and_attaches(sessions: Sessions) -> None:
    async with sessions() as first, sessions() as second:
        created = await ingest(first, fall(1))
        # The first is not committed yet; the second must wait for it.
        racing = asyncio.create_task(ingest(second, fall(2)))
        await asyncio.sleep(0.5)
        assert not racing.done()

        await first.commit()
        attached = await asyncio.wait_for(racing, timeout=10)
        await second.commit()

    assert attached.status is IngestStatus.ACCEPTED
    assert incident_of(attached) == incident_of(created)
    async with sessions() as session:
        assert await session.scalar(select(func.count()).select_from(Incident)) == 1
        tracks = await session.scalars(select(Participant.track_id))
        assert sorted(tracks) == [1, 2]


async def test_rolled_back_first_lets_the_second_create(sessions: Sessions) -> None:
    # The lock ends with the transaction, however it ends.
    async with sessions() as first, sessions() as second:
        await ingest(first, fall(1))
        racing = asyncio.create_task(ingest(second, fall(2)))
        await asyncio.sleep(0.5)

        await first.rollback()
        created = await asyncio.wait_for(racing, timeout=10)
        await second.commit()

    assert created.status is IngestStatus.ACCEPTED
    async with sessions() as session:
        (incident,) = await session.scalars(select(Incident))
        assert str(incident.id) == incident_of(created)


async def test_another_type_does_not_wait(sessions: Sessions) -> None:
    # The lock is per camera and type: a fire is not held up by a fall.
    async with sessions() as first, sessions() as second:
        await ingest(first, fall(1))
        created = await asyncio.wait_for(ingest(second, fire()), timeout=2)
        await second.commit()
        await first.commit()

    assert created.status is IngestStatus.ACCEPTED
    async with sessions() as session:
        assert await session.scalar(select(func.count()).select_from(Incident)) == 2
