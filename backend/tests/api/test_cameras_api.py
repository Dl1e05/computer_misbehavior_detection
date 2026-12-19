"""Cameras over HTTP (SRS §8.3)."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, CameraSecret
from app.domain.camera import CameraStatus
from app.domain.incident import Role

# The same shapes as the fixtures (tests import nothing from conftest).
Headers = Callable[[Role], Awaitable[dict[str, str]]]
MakeCamera = Callable[[str], Awaitable[Camera]]

CAMERAS = "/api/v1/cameras"
# What must never leave the server (BE-FR-58), whoever asks.
SECRET_SOURCE = "rtsp://admin:camera-secret-42@10.0.0.5/stream"
SECRET_REF = "CAM_LOBBY_PASSWORD"
SECRET_SETTING = "lobby-camera-user"
LAST_SEEN = datetime(2026, 12, 5, 8, 59, tzinfo=UTC)


@pytest.mark.parametrize(
    "role", [Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR]
)
async def test_every_role_sees_the_cameras(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    # SRS §10 row 2: OP, HOS and ADM.
    response = await client.get(CAMERAS, headers=await headers_for(role))
    assert response.status_code == 200


async def test_not_logged_in_is_401(client: AsyncClient) -> None:
    response = await client.get(CAMERAS)
    assert response.status_code == 401


@pytest.mark.acceptance("T-SEC-01")
async def test_camera_shows_its_state_and_nothing_secret(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
) -> None:
    camera = await make_camera("cam-01")
    camera.source_ref = SECRET_SOURCE
    camera.access_settings = {"username": SECRET_SETTING}
    camera.status = CameraStatus.ONLINE
    camera.last_seen_at = LAST_SEEN
    db_session.add(CameraSecret(camera_id=camera.id, secret_ref=SECRET_REF))
    await db_session.flush()

    # Not even the Administrator gets a password or where it is kept.
    response = await client.get(CAMERAS, headers=await headers_for(Role.ADMINISTRATOR))

    assert response.json() == {
        "items": [
            {
                "id": str(camera.id),
                "code": "cam-01",
                "name": "Camera cam-01",
                "source_type": "rtsp",
                "enabled": True,
                "status": "online",
                "last_seen_at": "2026-12-05T08:59:00Z",
                "version": camera.version,
            }
        ]
    }
    for secret in (SECRET_SOURCE, "camera-secret-42", SECRET_REF, SECRET_SETTING):
        assert secret not in response.text


async def test_disabled_cameras_are_listed_too_in_code_order(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
) -> None:
    # The operator must see a switched-off camera, not a silently missing one.
    await make_camera("cam-03")
    off = await make_camera("cam-01")
    off.enabled = False
    await make_camera("cam-02")
    await db_session.flush()

    response = await client.get(CAMERAS, headers=await headers_for(Role.OPERATOR))

    items = response.json()["items"]
    assert [item["code"] for item in items] == ["cam-01", "cam-02", "cam-03"]
    assert [item["enabled"] for item in items] == [False, True, True]


async def test_no_cameras_is_an_empty_list(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(CAMERAS, headers=await headers_for(Role.OPERATOR))
    assert response.json() == {"items": []}


# The status of one camera


@pytest.mark.parametrize(
    "role", [Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR]
)
async def test_status_of_a_camera(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
    role: Role,
) -> None:
    camera = await make_camera("cam-01")
    camera.status = CameraStatus.ERROR
    camera.last_seen_at = LAST_SEEN
    camera.source_ref = SECRET_SOURCE
    await db_session.flush()

    response = await client.get(
        f"{CAMERAS}/{camera.id}/status", headers=await headers_for(role)
    )

    assert response.status_code == 200
    assert response.json() == {
        "camera_id": str(camera.id),
        "status": "error",
        "last_seen_at": "2026-12-05T08:59:00Z",
    }


async def test_never_seen_camera_has_no_last_seen(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")

    response = await client.get(
        f"{CAMERAS}/{camera.id}/status", headers=await headers_for(Role.OPERATOR)
    )

    assert response.json() == {
        "camera_id": str(camera.id),
        "status": "offline",
        "last_seen_at": None,
    }


async def test_status_of_an_unknown_camera_is_404(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(
        f"{CAMERAS}/{uuid.uuid4()}/status", headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_status_with_a_bad_camera_id_is_a_validation_error(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(
        f"{CAMERAS}/cam-01/status", headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 400


async def test_status_needs_a_login(
    client: AsyncClient, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    response = await client.get(f"{CAMERAS}/{camera.id}/status")
    assert response.status_code == 401
