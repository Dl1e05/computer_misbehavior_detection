"""A clip played the whole way: link, then content streamed from the real
clip storage through the API (SRS §13.6, T-ARC-01)."""

import io
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.storage import ClipStorage
from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import Camera, Clip, Incident, User
from app.domain.incident import (
    ClipRecordState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
)
from app.main import create_app

MakeCamera = Callable[[str], Awaitable[Camera]]
# Several chunks of the stream (64 KiB each).
VIDEO = b"\x00\x00\x00\x18ftypisom" + bytes(range(256)) * 1000


@pytest.fixture
async def api(
    db_session: AsyncSession, storage: ClipStorage
) -> AsyncIterator[AsyncClient]:
    app = create_app()
    app.state.session_factory = async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )
    app.state.clip_storage = storage
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


async def test_a_stored_clip_is_played_through_the_api(
    api: AsyncClient,
    db_session: AsyncSession,
    migrated_db: Settings,
    make_camera: MakeCamera,
    storage: ClipStorage,
) -> None:
    camera = await make_camera(f"cam-{uuid.uuid4().hex[:6]}")
    now = datetime.now(UTC)
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera.id,
        occurred_at=now,
        created_received_at=now,
        model_version="fall-1.0",
    )
    db_session.add(incident)
    await db_session.flush()
    key = f"incidents/{incident.id}/clips/playback.mp4"
    await storage.put(key, io.BytesIO(VIDEO), len(VIDEO), content_type="video/mp4")
    db_session.add(
        Clip(
            incident_id=incident.id,
            start_at=now - timedelta(seconds=5),
            end_at=now + timedelta(seconds=5),
            state=ClipRecordState.AVAILABLE,
            location=key,
            size_bytes=len(VIDEO),
            checksum="sha256:00",
        )
    )
    db_session.add(
        User(
            login="op-playback",
            password_hash=hash_password("playback-password"),
            role=Role.OPERATOR,
        )
    )
    await db_session.flush()
    session = await login(
        db_session,
        "op-playback",
        "playback-password",
        policy=LoginPolicy.from_settings(migrated_db),
        now=now,
    )

    link = await api.get(
        f"/api/v1/incidents/{incident.id}/clip",
        headers={"Authorization": f"Bearer {session.token}"},
    )
    assert link.status_code == 200, link.text
    url = link.json()["url"]

    whole = await api.get(url)
    assert (whole.status_code, whole.content) == (200, VIDEO)
    part = await api.get(url, headers={"Range": "bytes=70000-70009"})
    assert (part.status_code, part.content) == (206, VIDEO[70000:70010])
