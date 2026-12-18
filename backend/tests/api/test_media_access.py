"""The media server asks the BE about every request (MediaMTX http auth)."""

import logging
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession
from tests.api.conftest import Headers
from tests.conftest import MakeCamera

from app.auth.permissions import ROLE_PERMISSIONS
from app.config import Settings
from app.domain.incident import Role

URL = "/internal/media/auth"


def asked(**fields: Any) -> dict[str, Any]:
    # What MediaMTX 1.22 sends; "id" is null for control API calls.
    body = {
        "ip": "172.29.241.3",
        "user": "",
        "password": "",
        "token": "",
        "action": "read",
        "path": "cam-01",
        "protocol": "webrtc",
        "id": None,
        "query": "",
        "userAgent": "Mozilla/5.0",
    }
    return body | fields


async def answer(client: AsyncClient, **fields: Any) -> int:
    return (await client.post(URL, json=asked(**fields))).status_code


def token_of(headers: dict[str, str]) -> str:
    return headers["Authorization"].removeprefix("Bearer ")


# The backend's own login


@pytest.mark.parametrize("action", ["playback", "api"])
async def test_the_backend_may_copy_clips_and_use_the_api(
    client: AsyncClient, migrated_db: Settings, action: str
) -> None:
    password = migrated_db.media_server_password.get_secret_value()

    status = await answer(
        client,
        user=migrated_db.media_server_user,
        password=password,
        # MediaMTX copies a basic auth password into "token" too.
        token=password,
        action=action,
        path="",
        protocol="",
    )

    assert status == 204


@pytest.mark.parametrize("action", ["read", "publish", "metrics", "pprof"])
async def test_the_backend_login_may_do_nothing_else(
    client: AsyncClient, migrated_db: Settings, action: str
) -> None:
    password = migrated_db.media_server_password.get_secret_value()

    status = await answer(
        client,
        user=migrated_db.media_server_user,
        password=password,
        token=password,
        action=action,
    )

    assert status == 401


@pytest.mark.parametrize(
    ("user", "password"),
    [("right", "wrong"), ("wrong", "right"), ("right", ""), ("right", "right-ish")],
)
async def test_a_wrong_login_is_refused(
    client: AsyncClient, migrated_db: Settings, user: str, password: str
) -> None:
    real = {
        "right": migrated_db.media_server_user,
        "wrong": "intruder",
        "": "",
    }
    secret = migrated_db.media_server_password.get_secret_value()
    passwords = {"right": secret, "wrong": "guess", "": "", "right-ish": secret + "x"}

    status = await answer(
        client,
        user=real[user],
        password=passwords[password],
        action="playback",
    )

    assert status == 401


async def test_a_login_is_judged_by_itself_not_by_a_session_token(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera
) -> None:
    # A login that is not the backend's is refused even with a valid
    # session token beside it.
    await make_camera("cam-01")
    token = token_of(await headers_for(Role.OPERATOR))

    assert await answer(client, user="someone", password="x", token=token) == 401


# Inside the media server's container


@pytest.mark.parametrize("ip", ["127.0.0.1", "::1"])
@pytest.mark.parametrize("action", ["publish", "read", "api"])
async def test_the_container_itself_may_publish_read_and_check_health(
    client: AsyncClient, ip: str, action: str
) -> None:
    assert await answer(client, ip=ip, action=action, protocol="rtsp") == 204


@pytest.mark.parametrize("ip", ["127.0.0.2", "172.29.241.3", "10.0.0.5", ""])
@pytest.mark.parametrize("action", ["publish", "read", "api"])
async def test_no_one_else_may_publish_or_use_the_api(
    client: AsyncClient, ip: str, action: str
) -> None:
    assert await answer(client, ip=ip, action=action, protocol="rtsp") == 401


@pytest.mark.parametrize("action", ["playback", "metrics", "pprof"])
async def test_the_container_may_do_nothing_else_without_a_login(
    client: AsyncClient, action: str
) -> None:
    assert await answer(client, ip="127.0.0.1", action=action) == 401


# A browser watching live


@pytest.mark.parametrize(
    "role", [Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR]
)
async def test_a_logged_in_user_may_watch_a_camera_live(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera, role: Role
) -> None:
    await make_camera("cam-01")
    token = token_of(await headers_for(role))

    assert await answer(client, token=token) == 204


async def test_live_view_needs_a_session(
    client: AsyncClient, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")

    assert await answer(client) == 401
    assert await answer(client, token="not-a-session") == 401


async def test_a_logged_out_session_may_not_watch(
    client: AsyncClient, headers_for: Headers, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    headers = await headers_for(Role.OPERATOR)
    await client.post("/api/v1/auth/logout", headers=headers)

    assert await answer(client, token=token_of(headers)) == 401


async def test_a_user_without_the_permission_may_not_watch(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await make_camera("cam-01")
    token = token_of(await headers_for(Role.OPERATOR))
    monkeypatch.setitem(ROLE_PERMISSIONS, Role.OPERATOR, frozenset())

    assert await answer(client, token=token) == 401


async def test_only_registered_enabled_cameras_may_be_watched(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    db_session: AsyncSession,
) -> None:
    camera = await make_camera("cam-02")
    token = token_of(await headers_for(Role.OPERATOR))
    camera.enabled = False
    await db_session.flush()

    # A path with no camera (the media server may hold others).
    assert await answer(client, token=token, path="cam-unknown") == 401
    assert await answer(client, token=token, path="cam-02") == 401


@pytest.mark.parametrize(
    ("action", "protocol"),
    [
        ("read", "rtsp"),  # live, but not from a browser
        ("read", "hls"),
        ("playback", "webrtc"),  # recordings: through the BE's clips only
        ("publish", "webrtc"),
        ("api", ""),
    ],
)
async def test_a_session_allows_live_webrtc_only(
    client: AsyncClient,
    headers_for: Headers,
    make_camera: MakeCamera,
    action: str,
    protocol: str,
) -> None:
    await make_camera("cam-01")
    token = token_of(await headers_for(Role.HEAD_OF_SECURITY))

    assert await answer(client, token=token, action=action, protocol=protocol) == 401


# The route itself


async def test_a_refusal_is_logged_without_secrets(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="app.api.internal")

    await answer(client, user="intruder", password="hunter2-secret", token="tok-xyz")

    [record] = [r for r in caplog.records if r.name == "app.api.internal"]
    assert record.getMessage() == (
        "media access refused: BAD_LOGIN (action 'read', protocol 'webrtc')"
    )
    assert "hunter2" not in caplog.text
    assert "tok-xyz" not in caplog.text
    assert "intruder" not in caplog.text


async def test_missing_fields_are_empty_and_refused(client: AsyncClient) -> None:
    assert (await client.post(URL, json={})).status_code == 401


async def test_the_route_is_not_in_the_api_docs(client: AsyncClient) -> None:
    paths = (await client.get("/openapi.json")).json()["paths"]

    assert not [p for p in paths if p.startswith("/internal")]
