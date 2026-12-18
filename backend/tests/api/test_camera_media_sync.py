"""A saved camera change goes to the media server at once, best effort."""

import asyncio
import logging
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from tests.api.conftest import Headers
from tests.services.test_media_sync import FakeMediaServer

from app.api.v1 import cameras as cameras_api
from app.domain.camera import CameraSourceType
from app.domain.camera_logins import CameraLogin
from app.domain.incident import Role
from app.domain.media_paths import path_config
from app.services.media_sync import load_camera

URL = "/api/v1/cameras"
NEW = {
    "code": "cam-lobby",
    "name": "Lobby",
    "source_type": "rtsp",
    "source_ref": "rtsp://10.0.0.5/stream",
}


def app_of(client: AsyncClient) -> FastAPI:
    transport = client._transport
    assert isinstance(transport, ASGITransport)
    app = transport.app
    assert isinstance(app, FastAPI)
    return app


@pytest.fixture
def media(client: AsyncClient) -> FakeMediaServer:
    fake = FakeMediaServer()
    app_of(client).state.media_server = fake
    return fake


async def test_a_new_camera_gets_its_path_at_once(
    client: AsyncClient, headers_for: Headers, media: FakeMediaServer
) -> None:
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(URL, json=NEW, headers=admin)

    assert response.status_code == 201
    assert media.calls == [("add", "cam-lobby")]
    assert media.paths["cam-lobby"]["source"] == "rtsp://10.0.0.5/stream"


async def test_disabling_a_camera_removes_its_path(
    client: AsyncClient, headers_for: Headers, media: FakeMediaServer
) -> None:
    admin = await headers_for(Role.ADMINISTRATOR)
    created = (await client.post(URL, json=NEW, headers=admin)).json()

    response = await client.patch(
        f"{URL}/{created['id']}",
        json={"expected_version": created["version"], "enabled": False},
        headers=admin,
    )

    assert response.status_code == 200
    assert media.calls == [("add", "cam-lobby"), ("delete", "cam-lobby")]


async def test_a_new_source_replaces_the_path(
    client: AsyncClient, headers_for: Headers, media: FakeMediaServer
) -> None:
    admin = await headers_for(Role.ADMINISTRATOR)
    created = (await client.post(URL, json=NEW, headers=admin)).json()

    await client.patch(
        f"{URL}/{created['id']}",
        json={"expected_version": created["version"], "source_ref": "rtsp://h/2"},
        headers=admin,
    )

    assert media.calls[-1] == ("replace", "cam-lobby")
    assert media.paths["cam-lobby"]["source"] == "rtsp://h/2"


async def test_a_refused_change_is_not_synced(
    client: AsyncClient, headers_for: Headers, media: FakeMediaServer
) -> None:
    admin = await headers_for(Role.ADMINISTRATOR)

    bad = await client.post(
        URL, json=NEW | {"source_ref": "rtsp://admin:pw@h/s"}, headers=admin
    )

    assert bad.status_code == 400
    assert media.calls == []


async def test_a_media_server_that_is_down_does_not_fail_the_change(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    caplog: pytest.LogCaptureFixture,
) -> None:
    media.down = True
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(URL, json=NEW, headers=admin)

    assert response.status_code == 201
    assert "not synced to the media server now (MediaServerError)" in caplog.text


async def test_a_slow_media_server_does_not_hold_the_change(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(cameras_api, "MEDIA_SYNC_TIMEOUT", 0.05)

    async def hangs(name: str) -> dict[str, Any] | None:
        await asyncio.sleep(10)
        return None

    monkeypatch.setattr(media, "path_config", hangs)
    admin = await headers_for(Role.ADMINISTRATOR)

    async with asyncio.timeout(5):
        response = await client.post(URL, json=NEW, headers=admin)

    assert response.status_code == 201
    assert "(TimeoutError)" in caplog.text


async def test_a_bug_in_the_sync_does_not_fail_the_change(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def broken(name: str) -> dict[str, Any] | None:
        raise RuntimeError("bug")

    monkeypatch.setattr(media, "path_config", broken)
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(URL, json=NEW, headers=admin)

    assert response.status_code == 201
    [record] = [r for r in caplog.records if r.name == "app.api.v1.cameras"]
    assert record.levelno == logging.ERROR


async def test_without_a_media_server_the_change_is_just_saved(
    client: AsyncClient, headers_for: Headers
) -> None:
    admin = await headers_for(Role.ADMINISTRATOR)

    assert (await client.post(URL, json=NEW, headers=admin)).status_code == 201


async def test_a_camera_with_a_login_gets_it_only_in_the_media_server(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # T-SEC-01: the password is in the media server's path, nowhere else.
    caplog.set_level(logging.DEBUG)
    monkeypatch.setenv("CAM_LOBBY_LOGIN", "viewer:Pa55-w0rd")
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(
        URL, json=NEW | {"secret_ref": "CAM_LOBBY_LOGIN"}, headers=admin
    )
    listed = await client.get(URL, headers=admin)

    assert response.status_code == 201
    assert (
        media.paths["cam-lobby"]["source"] == "rtsp://viewer:Pa55-w0rd@10.0.0.5/stream"
    )
    for text in (response.text, listed.text, caplog.text):
        assert "Pa55-w0rd" not in text
        assert "CAM_LOBBY_LOGIN" not in text


async def test_the_database_read_has_no_time_limit(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Only the media server's part is timed: cancelling a query would leave
    # the request's session in doubt.
    monkeypatch.setattr(cameras_api, "MEDIA_SYNC_TIMEOUT", 0.05)

    async def slow(*args: Any) -> Any:
        await asyncio.sleep(0.2)
        return await load_camera(*args)

    monkeypatch.setattr(cameras_api, "load_camera", slow)
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(URL, json=NEW, headers=admin)

    assert response.status_code == 201
    assert media.calls == [("add", "cam-lobby")]


@pytest.mark.parametrize(
    ("change", "rewritten"),
    [
        ({"name": "Lobby 2"}, False),
        ({"enabled": True}, True),
        ({"source_type": "rtsp"}, True),
        ({"source_ref": "rtsp://10.0.0.5/stream"}, True),
        ({"secret_ref": "CAM_LOBBY_LOGIN"}, True),
    ],
)
async def test_a_login_path_is_rewritten_only_when_the_path_may_differ(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
    change: dict[str, Any],
    rewritten: bool,
) -> None:
    # A rewrite restarts the camera's stream: not for a new name.
    monkeypatch.setenv("CAM_LOBBY_LOGIN", "viewer:pw")
    admin = await headers_for(Role.ADMINISTRATOR)
    created = (
        await client.post(
            URL, json=NEW | {"secret_ref": "CAM_LOBBY_LOGIN"}, headers=admin
        )
    ).json()

    response = await client.patch(
        f"{URL}/{created['id']}",
        json={"expected_version": created["version"], **change},
        headers=admin,
    )

    assert response.status_code == 200
    assert (media.calls[-1] == ("replace", "cam-lobby")) is rewritten
    assert len(media.calls) == (2 if rewritten else 1)


async def test_a_new_camera_is_not_forced(
    client: AsyncClient,
    headers_for: Headers,
    media: FakeMediaServer,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A path left from before (same code, say after a database restore)
    # matching the camera, login and all, is kept as it is.
    monkeypatch.setenv("CAM_LOBBY_LOGIN", "viewer:pw")
    login = CameraLogin(user="viewer", password="pw")
    media.paths["cam-lobby"] = {
        "name": "cam-lobby",
        **path_config(CameraSourceType.RTSP, "rtsp://10.0.0.5/stream", login),
    }
    admin = await headers_for(Role.ADMINISTRATOR)

    response = await client.post(
        URL, json=NEW | {"secret_ref": "CAM_LOBBY_LOGIN"}, headers=admin
    )

    assert response.status_code == 201
    assert media.single_reads == 1
    assert media.calls == []
