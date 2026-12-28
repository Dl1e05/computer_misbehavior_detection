"""The ML service's read endpoints (SRS §8.3, BE-FR-63; decisions: §20)."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, Incident, ProcessedEvent, Zone
from app.domain.incident import IncidentStatus, IncidentType, Role, severity_for

# The same shapes as the fixtures (tests import nothing from conftest).
Headers = Callable[[Role], Awaitable[dict[str, str]]]
MakeCamera = Callable[[str], Awaitable[Camera]]

URL = "/api/v1/ml/cameras-zones"
# The value tests/conftest.py sets for ML_SERVICE_TOKEN.
ML_TOKEN = "test-ml-service-token-0123456789abcdef"
ML = {"Authorization": f"Bearer {ML_TOKEN}"}
SECRET_SOURCE = "rtsp://admin:camera-secret-42@10.0.0.5/stream"
TRIANGLE = [[0.2, 0.2], [0.8, 0.2], [0.5, 0.7]]


async def add_zone(
    session: AsyncSession, camera: Camera, name: str, *, active: bool = True
) -> Zone:
    zone = Zone(camera_id=camera.id, name=name, polygon=TRIANGLE, active=active)
    session.add(zone)
    await session.flush()
    return zone


# Who may read it


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no token"),
        pytest.param({"Authorization": "Bearer wrong-token"}, id="wrong token"),
        pytest.param({"Authorization": f"Bearer {ML_TOKEN}x"}, id="one character more"),
        pytest.param({"Authorization": f"Bearer {ML_TOKEN[:-1]}"}, id="one less"),
        pytest.param({"Authorization": ML_TOKEN}, id="not a Bearer header"),
    ],
)
async def test_without_the_service_token_is_401(
    client: AsyncClient, headers: dict[str, str]
) -> None:
    response = await client.get(URL, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


@pytest.mark.parametrize("role", list(Role))
async def test_a_users_login_is_not_the_services(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    # Not even the Administrator's: users and the service never mix.
    response = await client.get(URL, headers=await headers_for(role))
    assert response.status_code == 401


async def test_service_token_does_not_open_user_endpoints(client: AsyncClient) -> None:
    response = await client.get("/api/v1/cameras", headers=ML)
    assert response.status_code == 401


# What it gets


async def test_cameras_and_zones_in_the_ml_format(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    camera = await make_camera("cam-01")
    camera.source_ref = SECRET_SOURCE
    zone = await add_zone(db_session, camera, "Server room door")

    response = await client.get(URL, headers=ML)

    assert response.status_code == 200
    assert response.json() == {
        "cameras": [{"camera_id": "cam-01", "name": "Camera cam-01"}],
        "zones": [
            {
                "zone_id": str(zone.id),
                # The code: what ML events send as camera_id.
                "camera_id": "cam-01",
                "polygon": TRIANGLE,
                "version": 1,
                "active": True,
                "name": "Server room door",
            }
        ],
    }
    assert "camera-secret-42" not in response.text
    assert "10.0.0.5" not in response.text


async def test_only_enabled_cameras_and_their_active_zones(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    on = await make_camera("cam-02")
    off = await make_camera("cam-01")
    off.enabled = False
    await add_zone(db_session, on, "Hall")
    await add_zone(db_session, on, "Archive", active=False)
    await add_zone(db_session, on, "Door")
    # Active, but its camera is off: ML must not watch it.
    await add_zone(db_session, off, "Gate")

    response = await client.get(URL, headers=ML)

    body = response.json()
    assert [c["camera_id"] for c in body["cameras"]] == ["cam-02"]
    assert [(z["camera_id"], z["name"]) for z in body["zones"]] == [
        ("cam-02", "Door"),
        ("cam-02", "Hall"),
    ]


async def test_zones_follow_their_cameras_order(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    # Grouped by camera code, the same order as `cameras`. Six cameras: ids
    # are random, so a sort by id would match by luck only 1 time in 720.
    codes = [f"cam-{letter}" for letter in "abcdef"]
    for code in reversed(codes):
        await add_zone(db_session, await make_camera(code), "Z")

    body = (await client.get(URL, headers=ML)).json()

    assert [z["camera_id"] for z in body["zones"]] == codes


async def test_nothing_configured(client: AsyncClient) -> None:
    response = await client.get(URL, headers=ML)
    assert response.json() == {"cameras": [], "zones": []}


async def test_camera_switched_on_during_the_request(
    client: AsyncClient,
    make_camera: MakeCamera,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An admin switches a camera on right after the endpoint's first query.
    # The answer must still be one consistent picture: every zone with its
    # camera, never a 500.
    on = await make_camera("cam-01")
    off = await make_camera("cam-02")
    off.enabled = False
    await add_zone(db_session, on, "Hall")
    await add_zone(db_session, off, "Gate")
    real_execute, real_scalars = AsyncSession.execute, AsyncSession.scalars
    switched = False

    async def switch_on_once() -> None:
        nonlocal switched
        if not switched:
            switched = True
            await real_execute(
                db_session,
                update(Camera).where(Camera.id == off.id).values(enabled=True),
            )

    async def execute(self: AsyncSession, *args: Any, **kwargs: Any) -> Any:
        result = await real_execute(self, *args, **kwargs)
        await switch_on_once()
        return result

    async def scalars(self: AsyncSession, *args: Any, **kwargs: Any) -> Any:
        result = await real_scalars(self, *args, **kwargs)
        await switch_on_once()
        return result

    monkeypatch.setattr(AsyncSession, "execute", execute)
    monkeypatch.setattr(AsyncSession, "scalars", scalars)

    response = await client.get(URL, headers=ML)

    assert switched
    assert response.status_code == 200
    body = response.json()
    listed = {camera["camera_id"] for camera in body["cameras"]}
    assert {zone["camera_id"] for zone in body["zones"]} <= listed


async def test_camera_without_active_zones_is_listed(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    # ML may watch it for the other detectors (fire, falls, fights).
    camera = await make_camera("cam-01")
    await add_zone(db_session, camera, "Old", active=False)

    body = (await client.get(URL, headers=ML)).json()

    assert body == {
        "cameras": [{"camera_id": "cam-01", "name": "Camera cam-01"}],
        "zones": [],
    }


# Operators' decisions (the ML node's feedback)

DECISIONS = "/api/v1/ml/decisions"
SINCE = {"since": "2026-12-01T00:00:00Z"}


async def add_decided(
    session: AsyncSession, camera: Camera, *, events: int = 1
) -> tuple[Incident, list[uuid.UUID]]:
    at = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=severity_for(IncidentType.FALL),
        status=IncidentStatus.CONFIRMED,
        camera_id=camera.id,
        occurred_at=at,
        created_received_at=at,
        confirmed_at=at + timedelta(minutes=3),
        model_version="test-model-1",
    )
    session.add(incident)
    await session.flush()
    ids = sorted(uuid.uuid4() for _ in range(events))
    for event_id in ids:
        session.add(
            ProcessedEvent(
                event_id=event_id,
                payload_hash="0" * 64,
                result={"outcome": "accepted", "incident_id": str(incident.id)},
            )
        )
    await session.flush()
    return incident, ids


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no token"),
        pytest.param({"Authorization": "Bearer wrong-token"}, id="wrong token"),
    ],
)
async def test_decisions_need_the_service_token(
    client: AsyncClient, headers: dict[str, str]
) -> None:
    response = await client.get(DECISIONS, params=SINCE, headers=headers)
    assert response.status_code == 401


@pytest.mark.parametrize("role", list(Role))
async def test_decisions_are_not_for_users(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    # An operator sees the feed, but this list is the service's.
    headers = await headers_for(role)
    response = await client.get(DECISIONS, params=SINCE, headers=headers)
    assert response.status_code == 401


async def test_decisions_by_event_id(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    incident, (event_id,) = await add_decided(db_session, await make_camera("cam-01"))

    response = await client.get(DECISIONS, params=SINCE, headers=ML)

    assert response.status_code == 200
    assert response.json() == {
        "items": [
            {
                "event_id": str(event_id),
                "incident_id": str(incident.id),
                "status": "CONFIRMED",
                "decided_at": "2026-12-01T09:03:00Z",
                "occurred_at": "2026-12-01T09:00:00Z",
            }
        ],
        "next_cursor": None,
    }


async def test_decisions_come_in_pages(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    _, ids = await add_decided(db_session, await make_camera("cam-01"), events=3)

    first = (
        await client.get(DECISIONS, params=SINCE | {"limit": 2}, headers=ML)
    ).json()
    second = (
        await client.get(
            DECISIONS,
            params=SINCE | {"limit": 2, "cursor": first["next_cursor"]},
            headers=ML,
        )
    ).json()

    got = [item["event_id"] for item in first["items"] + second["items"]]
    assert got == [str(event_id) for event_id in ids]
    assert second["next_cursor"] is None


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({}, id="no since"),
        pytest.param({"since": "2026-12-01T00:00:00"}, id="since without timezone"),
        pytest.param(SINCE | {"limit": 0}, id="limit 0"),
        pytest.param(SINCE | {"limit": 201}, id="limit over 200"),
        pytest.param(SINCE | {"cursor": "not-ours"}, id="foreign cursor"),
    ],
)
async def test_bad_decision_queries_are_400(
    client: AsyncClient, params: dict[str, Any]
) -> None:
    response = await client.get(DECISIONS, params=params, headers=ML)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_since_as_the_ml_node_writes_it(
    client: AsyncClient, make_camera: MakeCamera, db_session: AsyncSession
) -> None:
    # ML's client sends Python's isoformat: +00:00, not Z (feedback/labels.py).
    _, (event_id,) = await add_decided(db_session, await make_camera("cam-01"))

    response = await client.get(
        DECISIONS,
        params={"since": "2026-12-01T09:00:00+00:00", "limit": 200},
        headers=ML,
    )

    assert response.status_code == 200
    assert [item["event_id"] for item in response.json()["items"]] == [str(event_id)]
