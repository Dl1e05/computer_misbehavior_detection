"""The media server's paths follow the cameras (services.media_sync)."""

import logging
import uuid
from collections.abc import Awaitable, Callable, Iterator
from itertools import count
from typing import Any

import pytest
from sqlalchemy import delete, update
from sqlalchemy.ext.asyncio import AsyncSession
from tests.conftest import MakeCamera

from app.archive.media import MediaServer, MediaServerError
from app.db.models import Camera, CameraSecret
from app.domain.camera import CameraSourceType
from app.domain.media_paths import path_config
from app.services.media_sync import (
    CameraPath,
    _plan,
    load_camera,
    sync_camera,
    sync_cameras,
)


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
        # Runs once the list is read: what happens meanwhile elsewhere.
        self.after_list: Callable[[], Awaitable[None]] | None = None

    async def path_configs(self) -> dict[str, dict[str, Any]]:
        if self.down:
            raise MediaServerError("ConnectError")
        listed = {name: shown(config) for name, config in self.paths.items()}
        if self.after_list is not None:
            await self.after_list()
        return listed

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


# Review fixes: rows from before the rules, reserved names, races, budget


async def test_a_file_source_saved_before_the_rules_is_never_used(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Its path goes into ffmpeg's command line: spaces or ".." would add
    # arguments or leave the videos folder.
    camera = await make_camera("cam-01")
    bad = "a.mp4 -y /recordings/x.mp4"
    await db_session.execute(
        update(Camera)
        .where(Camera.id == camera.id)
        .values(source_type=CameraSourceType.FILE, source_ref=bad),
        execution_options={"synchronize_session": False},
    )
    old = rtsp("rtsp://media-server/cam-01")
    media = FakeMediaServer({"cam-01": old})

    result = await sync_cameras(db_session, media)
    one = await sync_camera(db_session, media, camera.id)

    assert (result.failed, result.unfinished, one.failed) == (1, {camera.id}, 1)
    assert media.paths == {"cam-01": old}
    assert "cam-01 not synced: its source is not accepted" in caplog.text
    assert bad not in caplog.text


@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("code", ["test-pattern", "all_others", "All"])
async def test_a_camera_named_like_a_static_path_never_touches_it(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
    code: str,
    enabled: bool,
) -> None:
    # A row from before the code was refused: enabled it would overwrite the
    # media server's own path, disabled delete it.
    camera = await make_camera(code)
    camera.enabled = enabled
    await db_session.flush()
    static = {"name": code, "source": "publisher", "runOnInit": "ffmpeg ..."}
    media = FakeMediaServer({code: static})

    result = await sync_cameras(db_session, media, force_logins=True)
    one = await sync_camera(db_session, media, camera.id)

    assert media.calls == []
    assert media.paths == {code: static}
    assert (result.failed, one.failed) == (1, 1)
    assert "is a media server path of its own" in caplog.text


async def test_a_change_made_meanwhile_is_not_undone(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # The API disables (and syncs) the camera after the worker read the
    # list: the worker reads it again before writing, and adds nothing.
    camera = await make_camera("cam-01")
    media = FakeMediaServer()

    async def disabled_meanwhile() -> None:
        await db_session.execute(
            update(Camera).where(Camera.id == camera.id).values(enabled=False),
            execution_options={"synchronize_session": False},
        )

    media.after_list = disabled_meanwhile

    result = await sync_cameras(db_session, media)

    assert media.calls == []
    assert result.changed == 0


async def test_a_camera_gone_meanwhile_is_skipped(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await make_camera("cam-02")
    media = FakeMediaServer()

    async def deleted_meanwhile() -> None:
        await db_session.execute(
            delete(Camera).where(Camera.id == camera.id),
            execution_options={"synchronize_session": False},
        )

    media.after_list = deleted_meanwhile

    result = await sync_cameras(db_session, media)

    assert media.calls == [("add", "cam-02")]
    assert result.failed == 0


async def test_a_new_source_made_meanwhile_is_the_one_written(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    media = FakeMediaServer()

    async def moved_meanwhile() -> None:
        await db_session.execute(
            update(Camera)
            .where(Camera.id == camera.id)
            .values(source_ref="rtsp://10.0.0.9/new"),
            execution_options={"synchronize_session": False},
        )

    media.after_list = moved_meanwhile

    await sync_cameras(db_session, media)

    assert media.paths["cam-01"]["source"] == "rtsp://10.0.0.9/new"


async def test_the_sync_stops_at_its_budget_and_leaves_the_rest(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = await make_camera("cam-01")
    second = await make_camera("cam-02")
    third = await make_camera("cam-03")
    media = FakeMediaServer()
    # Each look at the clock is 6 s later: cam-01 at 6 s, cam-02 at 12 s.
    ticks: Iterator[int] = count(0, 6)

    result = await sync_cameras(db_session, media, budget=10, clock=lambda: next(ticks))

    assert media.calls == [("add", "cam-01")]
    assert result.unfinished == {second.id, third.id}
    assert first.id not in result.unfinished
    assert "stopped after 18s; 2 cameras left for the next one" in caplog.text


async def test_without_a_budget_every_camera_is_synced(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await make_camera("cam-02")
    ticks: Iterator[int] = count(0, 1000)

    result = await sync_cameras(
        db_session, FakeMediaServer(), clock=lambda: next(ticks)
    )

    assert result.added == 2


async def test_only_failed_cameras_are_unfinished(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    ok = await make_camera("cam-01")
    broken = await make_camera("cam-02")
    no_login = await make_camera("cam-03")
    await add_login(db_session, no_login, "CAM_03_LOGIN")
    await make_camera("cam-04")
    media = FakeMediaServer({"cam-04": rtsp("rtsp://media-server/cam-04")})
    media.failing.add("cam-02")

    result = await sync_cameras(db_session, media, {})

    assert result.unfinished == {broken.id, no_login.id}
    assert ok.id not in result.unfinished


async def test_forcing_some_cameras_rewrites_only_those(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    one = await make_camera("cam-01")
    two = await make_camera("cam-02")
    for camera, name in ((one, "CAM_01_LOGIN"), (two, "CAM_02_LOGIN")):
        await add_login(db_session, camera, name)
    environ = {"CAM_01_LOGIN": "v:1", "CAM_02_LOGIN": "v:2"}
    media = FakeMediaServer()
    await sync_cameras(db_session, media, environ)

    result = await sync_cameras(db_session, media, environ, force_logins={two.id})

    assert result.replaced == 1
    assert media.calls[-1] == ("replace", "cam-02")


async def test_load_camera_reads_what_is_committed_with_its_login(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    await add_login(db_session, camera, "CAM_01_LOGIN")

    loaded = await load_camera(db_session, camera.id)

    assert loaded == CameraPath(
        id=camera.id,
        code="cam-01",
        enabled=True,
        source_type=CameraSourceType.RTSP,
        source_ref=camera.source_ref,
        secret_ref="CAM_01_LOGIN",
    )
    assert await load_camera(db_session, uuid.uuid4()) is None


def test_a_plan_never_shows_the_password() -> None:
    camera = CameraPath(
        id=uuid.uuid4(),
        code="cam-01",
        enabled=True,
        source_type=CameraSourceType.RTSP,
        source_ref="rtsp://10.0.0.5/s",
        secret_ref="CAM_01_LOGIN",
    )

    plan = _plan(camera, None, {"CAM_01_LOGIN": "viewer:Pa55-w0rd"}, force_logins=False)

    assert "Pa55-w0rd" in plan.config["source"]
    assert "Pa55-w0rd" not in repr(plan)
