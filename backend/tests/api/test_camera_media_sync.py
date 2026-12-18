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
from app.domain.incident import Role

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
