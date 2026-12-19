"""A clip copied the whole way: the real media server's recording of cam-01
into the real clip storage, through the archive service (T-ARC-01)."""

from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta

import pytest
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.archive.conftest import TEST_STREAM

from app.archive.media import MediaServer
from app.archive.storage import ClipStorage
from app.db.models import Camera, Clip, Incident
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Severity,
)
from app.services.archive import RECORDING_LAG, copy_due_clips
from app.services.clip_retention import delete_expired_clips

WaitForRecording = Callable[[float], Awaitable[datetime]]
MakeCamera = Callable[[str], Awaitable[Camera]]


@pytest.mark.acceptance("T-ARC-01")
async def test_a_recorded_window_ends_up_in_the_storage(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    media: MediaServer,
    storage: ClipStorage,
    wait_for_recording: WaitForRecording,
) -> None:
    # The media server's test stream: its path name is the camera code.
    camera = await make_camera(TEST_STREAM)
    end = await wait_for_recording(3)
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera.id,
        occurred_at=end - timedelta(seconds=1),
        created_received_at=end - timedelta(seconds=1),
        model_version="fall-1.0",
    )
    db_session.add(incident)
    await db_session.flush()
    clip = Clip(
        incident_id=incident.id, start_at=end - timedelta(seconds=3), end_at=end
    )
    db_session.add(clip)
    await db_session.flush()
    factory = async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )

    assert await copy_due_clips(factory, media, storage, end + RECORDING_LAG) == 1

    await db_session.refresh(clip)
    await db_session.refresh(incident)
    assert (clip.state, incident.clip_state) == (
        ClipRecordState.AVAILABLE,
        ClipState.AVAILABLE,
    )
    assert clip.location is not None
    assert clip.size_bytes is not None and clip.size_bytes > 0
    assert await storage.size_of(clip.location) == clip.size_bytes


async def test_retention_deletes_the_stored_file(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    media: MediaServer,
    storage: ClipStorage,
    wait_for_recording: WaitForRecording,
) -> None:
    # The deletion procedure (§13.10) on the real storage: copied, then
    # past its period, the file is gone and the record says deleted.
    camera = await make_camera(TEST_STREAM)
    end = await wait_for_recording(3)
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera.id,
        occurred_at=end - timedelta(seconds=1),
        created_received_at=end - timedelta(seconds=1),
        model_version="fall-1.0",
    )
    db_session.add(incident)
    await db_session.flush()
    clip = Clip(
        incident_id=incident.id, start_at=end - timedelta(seconds=3), end_at=end
    )
    db_session.add(clip)
    await db_session.flush()
    factory = async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    assert await copy_due_clips(factory, media, storage, end + RECORDING_LAG) == 1
    await db_session.refresh(clip)
    location = clip.location
    assert location is not None

    period = timedelta(days=30)
    sweep = await delete_expired_clips(
        factory, storage, end + period + timedelta(seconds=1), period=period
    )

    assert sweep.deleted == 1
    assert await storage.size_of(location) is None
    await db_session.refresh(clip)
    await db_session.refresh(incident)
    assert (clip.state, incident.clip_state) == (
        ClipRecordState.DELETED,
        ClipState.DELETED,
    )
