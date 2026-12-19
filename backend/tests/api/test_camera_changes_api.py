"""Creating and changing cameras over HTTP (SRS §8.3), with real connections.

Real, committed rows (removed after): a refused change rolls the request's
session back and must still save its audit entry, and two admins saving at
the same moment must really run in parallel.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import AuditEntry, Camera, CameraSecret, User
from app.db.session import build_engine, create_session_factory
from app.domain.audit import AuditResult
from app.domain.incident import Role
from app.main import create_app
from app.services import cameras as cameras_service

PASSWORD = "correct-horse-battery"
CAMERAS = "/api/v1/cameras"
CAMERA_PASSWORD = "camera-secret-42"
SOURCE_WITH_LOGIN = f"rtsp://admin:{CAMERA_PASSWORD}@10.0.0.5/stream"
Sessions = async_sessionmaker[AsyncSession]
Headers = Callable[[Role], Awaitable[dict[str, str]]]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE cameras, users, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def client(sessions: Sessions) -> AsyncIterator[AsyncClient]:
    app = create_app()
    app.state.session_factory = sessions  # what the app's startup does
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def headers_for(sessions: Sessions, migrated_db: Settings) -> Headers:
    async def make(role: Role) -> dict[str, str]:
        name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        async with sessions() as session:
            session.add(
                User(login=name, password_hash=hash_password(PASSWORD), role=role)
            )
            await session.flush()
            new = await login(
                session,
                name,
                PASSWORD,
                policy=LoginPolicy.from_settings(migrated_db),
                now=datetime.now(UTC),
            )
            await session.commit()
        return {"Authorization": f"Bearer {new.token}"}

    return make


@pytest.fixture
async def admin(headers_for: Headers) -> dict[str, str]:
    return await headers_for(Role.ADMINISTRATOR)


def new_camera(**changes: Any) -> dict[str, Any]:
    return {
        "code": "cam-lobby",
        "name": "Lobby",
        "source_type": "rtsp",
        "source_ref": "rtsp://media-server/lobby",
        "secret_ref": "CAM_LOBBY_PASSWORD",
    } | changes


async def entries(sessions: Sessions, action: str) -> list[AuditEntry]:
    async with sessions() as session:
        found = await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == action)
            .order_by(AuditEntry.id)
        )
        return list(found)


async def created(client: AsyncClient, admin: dict[str, str], **changes: Any) -> Any:
    response = await client.post(CAMERAS, json=new_camera(**changes), headers=admin)
    assert response.status_code == 201, response.text
    return response.json()


# Creating


async def test_admin_creates_a_camera(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    response = await client.post(CAMERAS, json=new_camera(), headers=admin)

    assert response.status_code == 201
    body = response.json()
    assert body == {
        "id": body["id"],
        "code": "cam-lobby",
        "name": "Lobby",
        "source_type": "rtsp",
        "enabled": True,
        "status": "offline",
        "last_seen_at": None,
        "version": 1,
    }
    # The reference is kept, in its own table, and never shown.
    assert "CAM_LOBBY_PASSWORD" not in response.text
    async with sessions() as session:
        secret = await session.get_one(CameraSecret, uuid.UUID(body["id"]))
        assert secret.secret_ref == "CAM_LOBBY_PASSWORD"
    (entry,) = await entries(sessions, "camera.create")
    assert entry.result is AuditResult.SUCCESS
    assert entry.object_id == body["id"]
    assert entry.access_context["has_secret_ref"] is True
    stored = json.dumps(entry.access_context)
    assert "media-server" not in stored
    assert "CAM_LOBBY_PASSWORD" not in stored


async def test_camera_without_a_secret_ref(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    body = await created(client, admin, secret_ref=None)
    async with sessions() as session:
        assert await session.get(CameraSecret, uuid.UUID(body["id"])) is None


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_only_the_administrator_changes_cameras(
    client: AsyncClient, headers_for: Headers, admin: dict[str, str], role: Role
) -> None:
    # SRS §10 row 4.
    camera = await created(client, admin)
    headers = await headers_for(role)

    create = await client.post(CAMERAS, json=new_camera(code="cam-2"), headers=headers)
    patch = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={"expected_version": 1, "enabled": False},
        headers=headers,
    )

    assert (create.status_code, patch.status_code) == (403, 403)


@pytest.mark.acceptance("T-SEC-01")
async def test_login_in_the_source_is_refused_and_never_repeated(
    client: AsyncClient,
    admin: dict[str, str],
    sessions: Sessions,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)

    response = await client.post(
        CAMERAS, json=new_camera(source_ref=SOURCE_WITH_LOGIN), headers=admin
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CREDENTIALS_IN_SOURCE"
    async with sessions() as session:
        assert await session.scalar(select(Camera)) is None
    (entry,) = await entries(sessions, "camera.create")
    assert entry.result is AuditResult.FAILED
    assert entry.reason == "CREDENTIALS_IN_SOURCE"
    # Nowhere: not in the answer, the audit or the logs (BE-FR-58).
    assert CAMERA_PASSWORD not in response.text
    assert CAMERA_PASSWORD not in json.dumps(entry.access_context)
    assert CAMERA_PASSWORD not in caplog.text


@pytest.mark.acceptance("T-SEC-01")
async def test_password_as_secret_ref_is_refused_and_never_repeated(
    client: AsyncClient, admin: dict[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    # The likeliest mistake: the password typed where its NAME belongs.
    caplog.set_level(logging.DEBUG)

    response = await client.post(
        CAMERAS, json=new_camera(secret_ref=CAMERA_PASSWORD), headers=admin
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_SECRET_REF"
    assert CAMERA_PASSWORD not in response.text
    assert CAMERA_PASSWORD not in caplog.text


async def test_unknown_field_is_refused_without_its_value(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    # e.g. a UI sending the password in a field of its own.
    response = await client.post(
        CAMERAS, json=new_camera(password=CAMERA_PASSWORD), headers=admin
    )

    assert response.status_code == 400
    assert response.json()["error"]["details"] == {"fields": ["body.password"]}
    assert CAMERA_PASSWORD not in response.text


@pytest.mark.parametrize(
    ("changes", "field"),
    [
        pytest.param({"code": "cam lobby"}, "body.code", id="code with a space"),
        pytest.param({"code": ""}, "body.code", id="empty code"),
        pytest.param({"name": ""}, "body.name", id="empty name"),
        pytest.param({"name": "   "}, "body.name", id="blank name"),
        pytest.param({"name": "Lob\x00by"}, "body.name", id="U+0000 in name"),
        pytest.param({"source_type": "usb"}, "body.source_type", id="unknown type"),
        pytest.param({"source_ref": "x" * 2001}, "body.source_ref", id="too long"),
    ],
)
async def test_invalid_camera_is_a_validation_error(
    client: AsyncClient, admin: dict[str, str], changes: dict[str, Any], field: str
) -> None:
    response = await client.post(CAMERAS, json=new_camera(**changes), headers=admin)

    assert response.status_code == 400
    assert response.json()["error"]["details"] == {"fields": [field]}


async def test_code_taken_is_409(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    await created(client, admin)

    response = await client.post(CAMERAS, json=new_camera(name="Other"), headers=admin)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "CODE_TAKEN"
    (_, refused) = await entries(sessions, "camera.create")
    assert (refused.result, refused.reason) == (AuditResult.FAILED, "CODE_TAKEN")
    assert refused.access_context["code"] == "cam-lobby"


async def test_two_admins_adding_the_same_code_at_once(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    # Whoever is second gets a 409, never a 500.
    responses = await asyncio.gather(
        *(client.post(CAMERAS, json=new_camera(), headers=admin) for _ in range(2))
    )

    assert sorted(r.status_code for r in responses) == [201, 409]
    async with sessions() as session:
        assert len(list(await session.scalars(select(Camera)))) == 1


async def test_name_is_saved_without_padding(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    camera = await created(client, admin, name="  Lobby  ")
    assert camera["name"] == "Lobby"


# Changing


async def test_rename_and_disable(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    camera = await created(client, admin)

    response = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={"expected_version": 1, "name": "Lobby east", "enabled": False},
        headers=admin,
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["name"], body["enabled"], body["version"]) == ("Lobby east", False, 2)
    assert body["code"] == "cam-lobby"
    (entry,) = await entries(sessions, "camera.update")
    assert entry.result is AuditResult.SUCCESS
    assert entry.access_context["changed"] == ["enabled", "name"]
    assert entry.access_context["enabled"] is False


async def test_stale_version_is_409_and_changes_nothing(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    camera = await created(client, admin)
    url = f"{CAMERAS}/{camera['id']}"
    await client.patch(
        url, json={"expected_version": 1, "name": "First"}, headers=admin
    )

    # Saved from a page loaded before that change.
    response = await client.patch(
        url, json={"expected_version": 1, "name": "Second"}, headers=admin
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "VERSION_CHANGED"
    assert response.json()["error"]["details"] == {"current_version": 2}
    async with sessions() as session:
        stored = await session.get_one(Camera, uuid.UUID(camera["id"]))
        assert stored.name == "First"
    refused = (await entries(sessions, "camera.update"))[-1]
    assert (refused.result, refused.reason) == (AuditResult.FAILED, "VERSION_CHANGED")


async def test_unknown_camera_is_404_and_denied(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    camera_id = uuid.uuid4()

    response = await client.patch(
        f"{CAMERAS}/{camera_id}",
        json={"expected_version": 1, "name": "X"},
        headers=admin,
    )

    assert response.status_code == 404
    (entry,) = await entries(sessions, "camera.update")
    assert (entry.result, entry.object_id) == (AuditResult.DENIED, str(camera_id))


async def test_new_source_is_checked_like_a_new_camera(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    camera = await created(client, admin)

    response = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={"expected_version": 1, "source_ref": SOURCE_WITH_LOGIN},
        headers=admin,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CREDENTIALS_IN_SOURCE"
    assert CAMERA_PASSWORD not in response.text


async def test_new_type_must_suit_the_address_kept(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    # "file" with the old rtsp:// address left as it is: refused.
    camera = await created(client, admin)

    response = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={"expected_version": 1, "source_type": "file"},
        headers=admin,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "INVALID_SOURCE"


async def test_switch_to_a_file_source(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    camera = await created(client, admin)

    response = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={
            "expected_version": 1,
            "source_type": "file",
            "source_ref": "videos/lobby.mp4",
        },
        headers=admin,
    )

    assert response.status_code == 200
    assert response.json()["source_type"] == "file"


async def test_secret_ref_replaced_then_removed(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    camera = await created(client, admin)
    url = f"{CAMERAS}/{camera['id']}"

    replaced = await client.patch(
        url, json={"expected_version": 1, "secret_ref": "CAM_LOBBY_NEW"}, headers=admin
    )
    removed = await client.patch(
        url, json={"expected_version": 2, "secret_ref": None}, headers=admin
    )

    # Its own table, but every saved change still steps the camera's version.
    assert [replaced.json()["version"], removed.json()["version"]] == [2, 3]
    async with sessions() as session:
        assert await session.get(CameraSecret, uuid.UUID(camera["id"])) is None
    changes = await entries(sessions, "camera.update")
    assert [e.access_context["changed"] for e in changes] == [
        ["secret_ref"],
        ["secret_ref"],
    ]
    assert "CAM_LOBBY_NEW" not in json.dumps([e.access_context for e in changes])


async def test_nothing_new_changes_nothing(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions
) -> None:
    camera = await created(client, admin)

    response = await client.patch(
        f"{CAMERAS}/{camera['id']}",
        json={
            "expected_version": 1,
            "name": "Lobby",
            "secret_ref": "CAM_LOBBY_PASSWORD",
        },
        headers=admin,
    )

    assert response.status_code == 200
    assert response.json()["version"] == 1
    assert await entries(sessions, "camera.update") == []


@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"name": "X"}, id="no expected_version"),
        pytest.param({"expected_version": 1, "name": None}, id="null name"),
        pytest.param({"expected_version": 1, "enabled": None}, id="null enabled"),
        # The code names the camera in ML events: never changed.
        pytest.param({"expected_version": 1, "code": "cam-2"}, id="code"),
    ],
)
async def test_invalid_change_is_a_validation_error(
    client: AsyncClient, admin: dict[str, str], body: dict[str, Any]
) -> None:
    camera = await created(client, admin)

    response = await client.patch(f"{CAMERAS}/{camera['id']}", json=body, headers=admin)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


async def test_two_admins_saving_at_once(
    client: AsyncClient,
    admin: dict[str, str],
    sessions: Sessions,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Both saw version 1: one change is saved, the other is told, never a
    # 500 and never one silently overwriting the other.
    camera = await created(client, admin)
    url = f"{CAMERAS}/{camera['id']}"
    real = cameras_service._set_secret_ref

    async def slow(*args: Any) -> bool:
        # Between reading the camera and writing it: without the row lock
        # both requests would read version 1 here.
        await asyncio.sleep(0.2)
        return await real(*args)

    monkeypatch.setattr(cameras_service, "_set_secret_ref", slow)

    responses = await asyncio.gather(
        *(
            client.patch(
                url,
                json={"expected_version": 1, "name": name, "secret_ref": "CAM_NEW"},
                headers=admin,
            )
            for name in ("East", "West")
        )
    )

    assert sorted(r.status_code for r in responses) == [200, 409]
    (saved,) = [r.json()["name"] for r in responses if r.status_code == 200]
    async with sessions() as session:
        stored = await session.get_one(Camera, uuid.UUID(camera["id"]))
        assert (stored.name, stored.version) == (saved, 2)


@pytest.mark.parametrize("code", ["test-pattern", "all_others", "all", "ALL_Others"])
async def test_a_media_server_path_name_is_refused_as_a_code(
    client: AsyncClient, admin: dict[str, str], sessions: Sessions, code: str
) -> None:
    # Such a camera would overwrite the media server's own path, or delete
    # it once disabled.
    response = await client.post(CAMERAS, json=new_camera(code=code), headers=admin)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "CODE_RESERVED"
    async with sessions() as session:
        assert await session.scalar(select(Camera)) is None
    (entry,) = await entries(sessions, "camera.create")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "CODE_RESERVED")


async def test_a_code_merely_like_a_path_name_is_accepted(
    client: AsyncClient, admin: dict[str, str]
) -> None:
    response = await client.post(
        CAMERAS, json=new_camera(code="test-pattern-2"), headers=admin
    )

    assert response.status_code == 201
