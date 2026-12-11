"""Creating and changing zones over HTTP (SRS §8.3), with real connections."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AuditEntry, Camera, Zone
from app.domain.audit import AuditResult
from app.domain.camera import CameraSourceType
from app.domain.incident import Role

# The same shapes as the fixtures (tests import nothing from conftest).
Headers = Callable[[Role], Awaitable[dict[str, str]]]
Sessions = async_sessionmaker[AsyncSession]

SQUARE = [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]]
TRIANGLE = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7]]


@pytest.fixture
async def admin(live_headers_for: Headers) -> dict[str, str]:
    return await live_headers_for(Role.ADMINISTRATOR)


@pytest.fixture
async def camera_id(live_sessions: Sessions) -> uuid.UUID:
    async with live_sessions() as session:
        camera = Camera(
            code="cam-01",
            name="Hall",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam-01",
        )
        session.add(camera)
        await session.commit()
        return camera.id


def zones_url(camera_id: uuid.UUID) -> str:
    return f"/api/v1/cameras/{camera_id}/zones"


async def entries(sessions: Sessions, action: str) -> list[AuditEntry]:
    async with sessions() as session:
        found = await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == action)
            .order_by(AuditEntry.id)
        )
        return list(found)


async def created(
    client: AsyncClient, admin: dict[str, str], camera_id: uuid.UUID, **changes: Any
) -> Any:
    body = {"name": "Server room door", "polygon": SQUARE} | changes
    response = await client.post(zones_url(camera_id), json=body, headers=admin)
    assert response.status_code == 201, response.text
    return response.json()


# Creating


async def test_admin_creates_a_zone(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
) -> None:
    response = await live_client.post(
        zones_url(camera_id),
        json={"name": "  Server room door ", "polygon": SQUARE},
        headers=admin,
    )

    assert response.status_code == 201
    body = response.json()
    assert body == {
        "id": body["id"],
        "camera_id": str(camera_id),
        "name": "Server room door",
        "polygon": SQUARE,
        "active": True,
        "version": 1,
    }
    (entry,) = await entries(live_sessions, "zone.create")
    assert entry.result is AuditResult.SUCCESS
    assert entry.object_id == body["id"]
    assert entry.access_context["camera_id"] == str(camera_id)


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_only_the_administrator_changes_zones(
    live_client: AsyncClient,
    live_headers_for: Headers,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    role: Role,
) -> None:
    # SRS §10 row 5.
    zone = await created(live_client, admin, camera_id)
    headers = await live_headers_for(role)

    create = await live_client.post(
        zones_url(camera_id), json={"name": "X", "polygon": SQUARE}, headers=headers
    )
    patch = await live_client.patch(
        f"/api/v1/zones/{zone['id']}",
        json={"expected_version": 1, "active": False},
        headers=headers,
    )

    assert (create.status_code, patch.status_code) == (403, 403)


async def test_zone_on_an_unknown_camera_is_404(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    unknown = uuid.uuid4()

    response = await live_client.post(
        zones_url(unknown), json={"name": "X", "polygon": SQUARE}, headers=admin
    )

    assert response.status_code == 404
    (entry,) = await entries(live_sessions, "zone.create")
    assert (entry.result, entry.reason) == (AuditResult.DENIED, "NOT_FOUND")
    assert entry.access_context["camera_id"] == str(unknown)


@pytest.mark.parametrize(
    "polygon",
    [
        pytest.param(SQUARE[:2], id="two points"),
        pytest.param([[0.1, 0.1], [1.5, 0.1], [0.5, 0.8]], id="outside the frame"),
        pytest.param([[0.1, 0.1], [0.5, 0.5], [0.9, 0.9]], id="all on one line"),
    ],
)
async def test_unusable_polygon_is_refused_and_audited(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
    polygon: list[list[float]],
) -> None:
    response = await live_client.post(
        zones_url(camera_id), json={"name": "X", "polygon": polygon}, headers=admin
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_POLYGON"
    async with live_sessions() as session:
        assert await session.scalar(select(Zone)) is None
    (entry,) = await entries(live_sessions, "zone.create")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "INVALID_POLYGON")


async def test_nan_in_a_polygon_is_a_400_not_a_500(
    live_client: AsyncClient, admin: dict[str, str], camera_id: uuid.UUID
) -> None:
    # Python's JSON reader takes NaN; Postgres JSONB would not.
    body = '{"name": "X", "polygon": [[0.1, NaN], [0.9, 0.1], [0.5, 0.8]]}'

    response = await live_client.post(
        zones_url(camera_id),
        content=body,
        headers=admin | {"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_POLYGON"


@pytest.mark.parametrize(
    ("body", "field"),
    [
        pytest.param({"name": "X", "polygon": [[0.1, 0.1, 0.1]] * 3}, "body.polygon.0"),
        pytest.param({"name": "X", "polygon": [[0.1, 0.1]] * 101}, "body.polygon"),
        pytest.param({"name": "X", "polygon": [["a", "b"]] * 3}, "body.polygon.0.0"),
        pytest.param({"name": "   ", "polygon": SQUARE}, "body.name"),
        # Strict numbers: lax mode would save these as 1.0, 0.0 and 0.5.
        pytest.param(
            {"name": "X", "polygon": [[True, False], [True, True], [False, True]]},
            "body.polygon.0.0",
        ),
        pytest.param(
            {"name": "X", "polygon": [["0.5", "0.1"], [0.9, 0.1], [0.5, 0.8]]},
            "body.polygon.0.0",
        ),
        pytest.param({"name": "X", "polygon": SQUARE, "version": 5}, "body.version"),
    ],
)
async def test_malformed_zone_is_a_validation_error(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    body: dict[str, Any],
    field: str,
) -> None:
    response = await live_client.post(zones_url(camera_id), json=body, headers=admin)

    assert response.status_code == 400
    assert field in response.json()["error"]["details"]["fields"]


async def test_whole_numbers_are_coordinates(
    live_client: AsyncClient, admin: dict[str, str], camera_id: uuid.UUID
) -> None:
    # JSON 0 and 1 are numbers like 0.0 and 1.0: strict mode still takes them.
    zone = await created(
        live_client, admin, camera_id, polygon=[[0, 0], [1, 0], [1, 1]]
    )
    assert zone["polygon"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]


# Changing


async def test_new_polygon_steps_the_version(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
) -> None:
    # BE-FR-62: ML sees a changed zone by its version.
    zone = await created(live_client, admin, camera_id)

    response = await live_client.patch(
        f"/api/v1/zones/{zone['id']}",
        json={"expected_version": 1, "polygon": TRIANGLE},
        headers=admin,
    )

    assert response.status_code == 200
    assert (response.json()["polygon"], response.json()["version"]) == (TRIANGLE, 2)
    async with live_sessions() as session:
        stored = await session.get_one(Zone, uuid.UUID(zone["id"]))
        assert (stored.polygon, stored.version) == (TRIANGLE, 2)
    (entry,) = await entries(live_sessions, "zone.update")
    assert entry.access_context["changed"] == ["polygon"]


async def test_switch_off_and_rename(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
) -> None:
    zone = await created(live_client, admin, camera_id)

    response = await live_client.patch(
        f"/api/v1/zones/{zone['id']}",
        json={"expected_version": 1, "active": False, "name": "Old door"},
        headers=admin,
    )

    body = response.json()
    assert (body["active"], body["name"], body["version"]) == (False, "Old door", 2)
    (entry,) = await entries(live_sessions, "zone.update")
    assert entry.access_context["changed"] == ["active", "name"]
    assert entry.access_context["active"] is False


async def test_stale_version_is_409_and_changes_nothing(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
) -> None:
    zone = await created(live_client, admin, camera_id)
    url = f"/api/v1/zones/{zone['id']}"
    await live_client.patch(
        url, json={"expected_version": 1, "polygon": TRIANGLE}, headers=admin
    )

    response = await live_client.patch(
        url, json={"expected_version": 1, "active": False}, headers=admin
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "VERSION_CHANGED"
    assert response.json()["error"]["details"] == {"current_version": 2}
    async with live_sessions() as session:
        assert (await session.get_one(Zone, uuid.UUID(zone["id"]))).active is True
    refused = (await entries(live_sessions, "zone.update"))[-1]
    assert (refused.result, refused.reason) == (AuditResult.FAILED, "VERSION_CHANGED")


async def test_unusable_new_polygon_is_refused(
    live_client: AsyncClient, admin: dict[str, str], camera_id: uuid.UUID
) -> None:
    zone = await created(live_client, admin, camera_id)

    response = await live_client.patch(
        f"/api/v1/zones/{zone['id']}",
        json={"expected_version": 1, "polygon": SQUARE[:2]},
        headers=admin,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_POLYGON"


async def test_unknown_zone_is_404_and_denied(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    zone_id = uuid.uuid4()

    response = await live_client.patch(
        f"/api/v1/zones/{zone_id}",
        json={"expected_version": 1, "name": "X"},
        headers=admin,
    )

    assert response.status_code == 404
    (entry,) = await entries(live_sessions, "zone.update")
    assert (entry.result, entry.object_id) == (AuditResult.DENIED, str(zone_id))


async def test_nothing_new_changes_nothing(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
) -> None:
    zone = await created(live_client, admin, camera_id)

    response = await live_client.patch(
        f"/api/v1/zones/{zone['id']}",
        json={"expected_version": 1, "polygon": SQUARE, "active": True},
        headers=admin,
    )

    assert response.json()["version"] == 1
    assert await entries(live_sessions, "zone.update") == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"polygon": SQUARE}, id="no expected_version"),
        pytest.param({"expected_version": 1, "polygon": None}, id="null polygon"),
        pytest.param({"expected_version": 1, "active": None}, id="null active"),
        # A zone drawn on one camera's picture means nothing on another's.
        pytest.param(
            {"expected_version": 1, "camera_id": str(uuid.uuid4())}, id="camera"
        ),
    ],
)
async def test_invalid_change_is_a_validation_error(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    body: dict[str, Any],
) -> None:
    zone = await created(live_client, admin, camera_id)

    response = await live_client.patch(
        f"/api/v1/zones/{zone['id']}", json=body, headers=admin
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_two_admins_saving_at_once(
    live_client: AsyncClient,
    admin: dict[str, str],
    camera_id: uuid.UUID,
    live_sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both saw version 1: one change is saved, the other is told.
    zone = await created(live_client, admin, camera_id)
    # The flush comes between reading the zone and writing it: slowed down,
    # both requests would read version 1 without the row lock.
    real_flush = AsyncSession.flush

    async def slow_flush(self: AsyncSession, *args: Any, **kwargs: Any) -> None:
        await asyncio.sleep(0.2)
        await real_flush(self, *args, **kwargs)

    monkeypatch.setattr(AsyncSession, "flush", slow_flush)

    responses = await asyncio.gather(
        *(
            live_client.patch(
                f"/api/v1/zones/{zone['id']}",
                json={"expected_version": 1, "name": name},
                headers=admin,
            )
            for name in ("East", "West")
        )
    )

    assert sorted(r.status_code for r in responses) == [200, 409]
    (saved,) = [r.json()["name"] for r in responses if r.status_code == 200]
    async with live_sessions() as session:
        stored = await session.get_one(Zone, uuid.UUID(zone["id"]))
        assert (stored.name, stored.version) == (saved, 2)
