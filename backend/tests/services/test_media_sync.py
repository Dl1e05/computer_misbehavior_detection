"""The media server's paths follow the cameras (services.media_sync)."""

import logging
import uuid
from typing import Any

import pytest
from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from tests.conftest import MakeCamera

from app.archive.media import MediaServer, MediaServerError
from app.db.models import Camera, CameraSecret
from app.domain.camera import CameraSourceType
from app.domain.media_paths import path_config
from app.services.media_sync import sync_camera, sync_cameras


def shown(config: dict[str, Any]) -> dict[str, Any]:
    # As MediaMTX 1.22 reads a path back: a login is never shown.
    source = str(config.get("source", ""))
    if "@" in source:
        scheme, rest = source.split("://", 1)
        source = f"{scheme}://<redacted>:<redacted>@{rest.rsplit('@', 1)[1]}"
    return {**config, "source": source} if "source" in config else dict(config)


class FakeMediaServer(MediaServer):
    """The control API's paths, in memory; `paths` holds what was really
    written, reading gives what MediaMTX shows."""

    def __init__(self, paths: dict[str, dict[str, Any]] | None = None) -> None:
        self.paths: dict[str, dict[str, Any]] = dict(paths or {})
        self.calls: list[tuple[str, str]] = []
        self.failing: set[str] = set()
        self.down = False
        self.single_reads = 0

    async def path_configs(self) -> dict[str, dict[str, Any]]:
        if self.down:
            raise MediaServerError("ConnectError")
        return {name: shown(config) for name, config in self.paths.items()}

    async def path_config(self, name: str) -> dict[str, Any] | None:
        self.single_reads += 1
        if self.down:
            raise MediaServerError("ConnectError")
        config = self.paths.get(name)
        return None if config is None else shown(config)

    async def add_path(self, name: str, config: dict[str, Any]) -> None:
        self._record("add", name)
        self.paths[name] = {"name": name, "record": True, **config}

    async def replace_path(self, name: str, config: dict[str, Any]) -> None:
        self._record("replace", name)
        self.paths[name] = {"name": name, "record": True, **config}

    async def delete_path(self, name: str) -> None:
        self._record("delete", name)
        self.paths.pop(name, None)

    def _record(self, action: str, name: str) -> None:
        if name in self.failing:
            raise MediaServerError("media server answered 400")
        self.calls.append((action, name))


def rtsp(source: str) -> dict[str, Any]:
    return path_config(CameraSourceType.RTSP, source)


async def test_an_enabled_camera_without_a_path_gets_one(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    media = FakeMediaServer()

    result = await sync_cameras(db_session, media)

    assert media.calls == [("add", "cam-01")]
    assert media.paths["cam-01"]["source"] == camera.source_ref
    assert (result.added, result.changed, result.failed) == (1, 1, 0)


async def test_every_camera_is_compared_with_one_list(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # One request for the list, not one per camera.
    for number in range(3):
        await make_camera(f"cam-0{number}")
    media = FakeMediaServer()

    await sync_cameras(db_session, media)

    assert media.single_reads == 0
    assert len(media.calls) == 3


async def test_a_path_as_wanted_is_left_alone(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    media = FakeMediaServer({"cam-01": rtsp(camera.source_ref)})

    result = await sync_cameras(db_session, media)

    assert media.calls == []
    assert result.changed == 0


async def test_a_changed_source_replaces_the_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    media = FakeMediaServer({"cam-01": rtsp("rtsp://old-address/cam")})

    result = await sync_cameras(db_session, media)

    assert media.calls == [("replace", "cam-01")]
    assert media.paths["cam-01"]["source"] == "rtsp://media-server/cam-01"
    assert result.replaced == 1


async def test_a_disabled_camera_loses_its_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.enabled = False
    await make_camera("cam-02")
    await db_session.flush()
    media = FakeMediaServer({"cam-01": rtsp(camera.source_ref)})

    result = await sync_cameras(db_session, media)

    assert media.calls == [("delete", "cam-01"), ("add", "cam-02")]
    assert "cam-01" not in media.paths
    assert (result.deleted, result.added) == (1, 1)


async def test_a_disabled_camera_without_a_path_needs_nothing(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.enabled = False
    await db_session.flush()
    media = FakeMediaServer()

    assert (await sync_cameras(db_session, media)).changed == 0
    assert media.calls == []


async def test_paths_that_are_not_cameras_are_never_touched(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    static: dict[str, dict[str, Any]] = {
        "all_others": {"source": "publisher"},
        "test-pattern": {"x": 1},
    }
    media = FakeMediaServer(static)

    await sync_cameras(db_session, media)

    assert media.calls == [("add", "cam-01")]
    assert {k: media.paths[k] for k in static} == static


async def test_one_path_failing_does_not_stop_the_others(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await make_camera("cam-01")
    await make_camera("cam-02")
    media = FakeMediaServer()
    media.failing.add("cam-01")

    result = await sync_cameras(db_session, media)

    assert media.calls == [("add", "cam-02")]
    assert (result.added, result.failed) == (1, 1)
    assert "media path of camera cam-01 not synced" in caplog.text


async def test_a_media_server_that_cannot_be_asked_is_raised(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    media = FakeMediaServer()
    media.down = True

    with pytest.raises(MediaServerError):
        await sync_cameras(db_session, media)


async def test_the_source_never_reaches_the_logs(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="app.services.media_sync")
    camera = await make_camera("cam-01")
    await make_camera("cam-02")
    media = FakeMediaServer({"cam-01": rtsp("rtsp://old/cam")})
    media.failing.add("cam-02")

    await sync_cameras(db_session, media)

    assert "media path of camera cam-01 updated" in caplog.text
    assert camera.source_ref not in caplog.text
    assert "rtsp://" not in caplog.text


async def test_one_camera_is_synced_as_saved_now(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    other = await make_camera("cam-02")
    media = FakeMediaServer()

    result = await sync_camera(db_session, media, camera.id)

    # Only that camera.
    assert media.calls == [("add", "cam-01")]
    assert result.added == 1
    assert other.code not in media.paths


async def test_one_camera_is_read_again_before_syncing(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # The latest saved state counts, not an older copy in the session.
    camera = await make_camera("cam-01")
    media = FakeMediaServer({"cam-01": rtsp(camera.source_ref)})
    await db_session.execute(
        update(Camera)
        .where(Camera.id == camera.id)
        .values(enabled=False)
        # As another request would: the copy in this session stays old.
        .execution_options(synchronize_session=False)
    )
    assert camera.enabled is True

    await sync_camera(db_session, media, camera.id)

    assert media.calls == [("delete", "cam-01")]


async def test_an_unknown_camera_needs_nothing(db_session: AsyncSession) -> None:
    media = FakeMediaServer()

    assert (await sync_camera(db_session, media, uuid.uuid4())).changed == 0
    assert media.calls == []


# Camera logins from the environment


async def add_login(session: AsyncSession, camera: Camera, ref: str) -> None:
    session.add(CameraSecret(camera_id=camera.id, secret_ref=ref))
    await session.flush()


async def test_a_cameras_login_goes_into_its_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()

    await sync_cameras(db_session, media, {"CAM_01_LOGIN": "viewer:s3cret"})

    assert media.paths["cam-01"]["source"] == "rtsp://viewer:s3cret@media-server/cam-01"


async def test_a_new_password_replaces_the_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()
    await sync_cameras(db_session, media, {"CAM_01_LOGIN": "viewer:old"})

    # Not seen by comparing (the login is hidden): written when forced.
    unforced = await sync_cameras(db_session, media, {"CAM_01_LOGIN": "viewer:new"})
    result = await sync_cameras(
        db_session, media, {"CAM_01_LOGIN": "viewer:new"}, force_logins=True
    )

    assert unforced.changed == 0
    assert result.replaced == 1
    assert media.paths["cam-01"]["source"] == "rtsp://viewer:new@media-server/cam-01"


@pytest.mark.parametrize(
    "environ",
    [{}, {"CAM_01_LOGIN": "no-colon"}],
    ids=["not set", "malformed"],
)
async def test_an_unusable_login_leaves_the_path_as_it_is(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
    environ: dict[str, str],
) -> None:
    # Replacing a working path with one that has no login would stop it.
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    working = rtsp("rtsp://viewer:old@media-server/cam-01")
    media = FakeMediaServer({"cam-01": working})

    result = await sync_cameras(db_session, media, environ)

    assert media.calls == []
    assert media.paths["cam-01"] == working
    assert result.failed == 1
    assert "camera cam-01 not synced: its login is unusable" in caplog.text
    # Neither the variable's name nor anything of its value.
    assert "CAM_01_LOGIN" not in caplog.text
    assert "no-colon" not in caplog.text


async def test_a_camera_whose_login_is_unusable_gets_no_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()

    result = await sync_cameras(db_session, media, {})

    assert media.paths == {}
    assert (result.added, result.failed) == (0, 1)


async def test_a_disabled_camera_needs_no_login_to_lose_its_path(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.enabled = False
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer({"cam-01": rtsp("rtsp://media-server/cam-01")})

    result = await sync_cameras(db_session, media, {})

    assert media.calls == [("delete", "cam-01")]
    assert result.failed == 0


async def test_a_file_camera_ignores_a_login(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.source_type = CameraSourceType.FILE
    camera.source_ref = "demo/a.mp4"
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()

    result = await sync_cameras(db_session, media, {})

    assert result.added == 1
    assert media.paths["cam-01"]["source"] == "publisher"


async def test_one_camera_sync_uses_its_login(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()

    await sync_camera(db_session, media, camera.id, {"CAM_01_LOGIN": "v:pw"})

    assert media.paths["cam-01"]["source"] == "rtsp://v:pw@media-server/cam-01"


async def test_logins_come_from_the_process_environment(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    monkeypatch.setenv("CAM_01_LOGIN", "env-user:env-pw")
    media = FakeMediaServer()

    await sync_cameras(db_session, media)

    assert (
        media.paths["cam-01"]["source"] == "rtsp://env-user:env-pw@media-server/cam-01"
    )


async def test_the_password_never_reaches_the_logs(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    second = await make_camera("cam-02")
    await add_login(db_session, second, "CAM_02_LOGIN")
    media = FakeMediaServer({"cam-01": rtsp("rtsp://media-server/cam-01")})
    media.failing.add("cam-02")

    await sync_cameras(
        db_session, media, {"CAM_01_LOGIN": "u1:pw-one", "CAM_02_LOGIN": "u2:pw-two"}
    )

    assert "pw-one" not in caplog.text
    assert "pw-two" not in caplog.text
    assert "CAM_0" not in caplog.text


async def test_a_path_with_a_login_is_not_replaced_on_every_sync(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # The media server shows the login hidden; that must count as the same.
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()
    environ = {"CAM_01_LOGIN": "viewer:pw"}
    await sync_cameras(db_session, media, environ)

    again = await sync_cameras(db_session, media, environ)

    assert again.changed == 0
    assert media.calls == [("add", "cam-01")]


async def test_forcing_rewrites_only_paths_with_a_login(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    with_login = await make_camera("cam-01")
    await add_login(db_session, with_login, "CAM_01_LOGIN")
    await make_camera("cam-02")
    media = FakeMediaServer()
    environ = {"CAM_01_LOGIN": "viewer:pw"}
    await sync_cameras(db_session, media, environ)

    forced = await sync_cameras(db_session, media, environ, force_logins=True)

    assert forced.replaced == 1
    assert media.calls[-1] == ("replace", "cam-01")


async def test_after_a_change_one_camera_with_a_login_is_written_again(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # The change may have been its password: sync_camera forces by default.
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")
    media = FakeMediaServer()
    await sync_camera(db_session, media, camera.id, {"CAM_01_LOGIN": "v:old"})

    result = await sync_camera(db_session, media, camera.id, {"CAM_01_LOGIN": "v:new"})
    unforced = await sync_camera(
        db_session, media, camera.id, {"CAM_01_LOGIN": "v:new"}, force_logins=False
    )

    assert result.replaced == 1
    assert unforced.changed == 0
    assert media.paths["cam-01"]["source"] == "rtsp://v:new@media-server/cam-01"


async def test_forcing_leaves_a_camera_without_a_login_alone(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    media = FakeMediaServer()
    await sync_camera(db_session, media, camera.id)

    assert (await sync_camera(db_session, media, camera.id)).changed == 0
