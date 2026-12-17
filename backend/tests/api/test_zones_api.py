"""Zones over HTTP (SRS §8.3)."""

import uuid
from collections.abc import Awaitable, Callable

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, Zone
from app.domain.incident import Role

# The same shapes as the fixtures (tests import nothing from conftest).
Headers = Callable[[Role], Awaitable[dict[str, str]]]
MakeCamera = Callable[[str], Awaitable[Camera]]


def zones_url(camera_id: uuid.UUID) -> str:
    return f"/api/v1/cameras/{camera_id}/zones"


async def add_zone(
    session: AsyncSession, camera: Camera, name: str, *, active: bool = True
) -> Zone:
    zone = Zone(
        camera_id=camera.id,
        name=name,
        polygon=[[0.1, 0.1], [0.9, 0.1], [0.5, 0.8]],
        active=active,
    )
    session.add(zone)
    await session.flush()
    return zone


@pytest.mark.parametrize(
    "role", [Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR]
)
async def test_every_role_sees_the_zones(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera, role: Role
) -> None:
    # SRS §10 row 3.
    camera = await make_camera("cam-01")
    response = await client.get(zones_url(camera.id), headers=await headers_for(role))
    assert response.status_code == 200


async def test_not_logged_in_is_401(
    client: AsyncClient, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    response = await client.get(zones_url(camera.id))
    assert response.status_code == 401


async def test_zone_has_its_polygon_and_version(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
) -> None:
    camera = await make_camera("cam-01")
    zone = await add_zone(db_session, camera, "Server room door")

    response = await client.get(
        zones_url(camera.id), headers=await headers_for(Role.OPERATOR)
    )

    assert response.json() == {
        "items": [
            {
                "id": str(zone.id),
                "camera_id": str(camera.id),
                "name": "Server room door",
                "polygon": [[0.1, 0.1], [0.9, 0.1], [0.5, 0.8]],
                "active": True,
                "version": 1,
            }
        ]
    }


async def test_only_this_cameras_zones_inactive_too_by_name(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
) -> None:
    camera = await make_camera("cam-01")
    other = await make_camera("cam-02")
    await add_zone(db_session, camera, "Hall")
    await add_zone(db_session, camera, "Archive", active=False)
    await add_zone(db_session, other, "Elsewhere")

    response = await client.get(
        zones_url(camera.id), headers=await headers_for(Role.OPERATOR)
    )

    items = response.json()["items"]
    assert [(item["name"], item["active"]) for item in items] == [
        ("Archive", False),
        ("Hall", True),
    ]


async def test_camera_without_zones_is_an_empty_list(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    response = await client.get(
        zones_url(camera.id), headers=await headers_for(Role.OPERATOR)
    )
    assert response.json() == {"items": []}


async def test_unknown_camera_is_404(client: AsyncClient, headers_for: Headers) -> None:
    # Not an empty list: a typo in the id must not look like "no zones".
    response = await client.get(
        zones_url(uuid.uuid4()), headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
