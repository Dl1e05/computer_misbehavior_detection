"""Why the media server's requests are refused: the reason is logged."""

from datetime import UTC, datetime

import pytest
from sqlalchemy.ext.asyncio import AsyncSession
from tests.conftest import MakeCamera

from app.config import Settings
from app.db.models import User
from app.domain.incident import Role
from app.services.media_access import (
    MediaLogin,
    MediaRefusal,
    MediaRequest,
    check_media_access,
)

BACKEND = MediaLogin(user="backend", password="backend-password")


def live(token: str, path: str = "cam-01") -> MediaRequest:
    return MediaRequest(
        ip="172.29.241.3",
        user="",
        password="",
        token=token,
        action="read",
        path=path,
        protocol="webrtc",
    )


async def reason(
    session: AsyncSession, request: MediaRequest, settings: Settings
) -> MediaRefusal | None:
    return await check_media_access(
        session,
        request,
        backend=BACKEND,
        session_key=settings.session_signing_key.get_secret_value(),
        now=datetime.now(UTC),
    )


@pytest.mark.parametrize(
    ("request_", "expected"),
    [
        (live(""), MediaRefusal.NO_SESSION),
        (live("no-such-session"), MediaRefusal.NO_SESSION),
        (
            MediaRequest("10.0.0.1", "backend", "nope", "nope", "playback", "", ""),
            MediaRefusal.BAD_LOGIN,
        ),
        (
            MediaRequest(
                "10.0.0.1", "backend", "backend-password", "", "read", "cam-01", "rtsp"
            ),
            MediaRefusal.NOT_ALLOWED,
        ),
        (
            MediaRequest("10.0.0.1", "", "", "", "publish", "cam-01", "rtsp"),
            MediaRefusal.NOT_ALLOWED,
        ),
    ],
)
async def test_the_reason_of_a_refusal(
    db_session: AsyncSession,
    migrated_db: Settings,
    request_: MediaRequest,
    expected: MediaRefusal,
) -> None:
    assert await reason(db_session, request_, migrated_db) is expected


async def test_an_empty_token_is_refused_without_asking_the_database(
    db_session: AsyncSession, migrated_db: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_query(*args: object, **kwargs: object) -> None:
        raise AssertionError("asked the database")

    monkeypatch.setattr("app.services.media_access.authenticate", no_query)

    assert await reason(db_session, live(""), migrated_db) is MediaRefusal.NO_SESSION


async def test_unknown_and_disabled_cameras_are_told_apart(
    db_session: AsyncSession,
    migrated_db: Settings,
    make_camera: MakeCamera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def operator(*args: object, **kwargs: object) -> User:
        return User(login="op", password_hash="x", role=Role.OPERATOR)

    monkeypatch.setattr("app.services.media_access.authenticate", operator)
    camera = await make_camera("cam-03")
    camera.enabled = False
    await db_session.flush()

    unknown = await reason(db_session, live("t", "cam-none"), migrated_db)
    disabled = await reason(db_session, live("t", "cam-03"), migrated_db)

    assert unknown is MediaRefusal.UNKNOWN_CAMERA
    assert disabled is MediaRefusal.CAMERA_DISABLED
