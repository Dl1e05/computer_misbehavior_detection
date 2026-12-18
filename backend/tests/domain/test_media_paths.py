"""A camera's path in the media server (domain.media_paths)."""

import shlex

import pytest

from app.domain.camera import CameraSourceType
from app.domain.camera_logins import CameraLogin
from app.domain.media_paths import (
    MANAGED_KEYS,
    VIDEOS_DIR,
    has_login,
    needs_change,
    path_config,
)

RTSP = CameraSourceType.RTSP
FILE = CameraSourceType.FILE


def test_a_stream_camera_is_pulled_all_the_time() -> None:
    config = path_config(RTSP, "rtsp://10.0.0.5:554/stream")

    assert config == {
        "source": "rtsp://10.0.0.5:554/stream",
        # Recorded even when nobody watches: clips are cut from it.
        "sourceOnDemand": False,
        "runOnInit": "",
        "runOnInitRestart": False,
    }


def test_a_file_camera_plays_its_video_in_a_loop() -> None:
    config = path_config(FILE, "demo/fight_01.mp4")
    command = shlex.split(config["runOnInit"])

    assert config["source"] == "publisher"
    assert config["runOnInitRestart"] is True
    assert config["sourceOnDemand"] is False
    # The file is one argument, inside the videos folder, looped.
    assert command[command.index("-i") + 1] == f"{VIDEOS_DIR}/demo/fight_01.mp4"
    assert command[command.index("-stream_loop") + 1] == "-1"
    assert command[-1] == "rtsp://localhost:$RTSP_PORT/$MTX_PATH"


@pytest.mark.parametrize("source_type", [RTSP, FILE])
def test_every_config_sets_every_managed_key(source_type: CameraSourceType) -> None:
    # So switching a camera between kinds leaves nothing of the old one.
    assert tuple(path_config(source_type, "a.mp4")) == MANAGED_KEYS


def test_a_path_as_wanted_needs_no_change() -> None:
    desired = path_config(RTSP, "rtsp://h/s")
    # The media server sends back every key, ours among many.
    current = {**desired, "record": True, "maxReaders": 0, "name": "cam-01"}

    assert needs_change(current, desired) is False


@pytest.mark.parametrize("key", MANAGED_KEYS)
def test_any_managed_key_differing_needs_a_change(key: str) -> None:
    desired = path_config(FILE, "a.mp4")
    current = {**desired, key: "something else"}

    assert needs_change(current, desired) is True


def test_a_key_missing_on_the_server_needs_a_change() -> None:
    desired = path_config(RTSP, "rtsp://h/s")

    assert needs_change({"source": "rtsp://h/s"}, desired) is True


def test_a_stream_cameras_login_goes_into_its_address() -> None:
    config = path_config(
        RTSP, "rtsp://10.0.0.5/s", CameraLogin(user="viewer", password="pw")
    )

    assert config["source"] == "rtsp://viewer:pw@10.0.0.5/s"


def test_a_file_camera_needs_no_login() -> None:
    plain = path_config(FILE, "a.mp4")

    assert path_config(FILE, "a.mp4", CameraLogin(user="u", password="p")) == plain


def test_a_login_is_compared_as_the_media_server_shows_it() -> None:
    desired = path_config(
        RTSP, "rtsp://10.0.0.5:554/s", CameraLogin(user="viewer", password="pw")
    )
    current = {**desired, "source": "rtsp://<redacted>:<redacted>@10.0.0.5:554/s"}

    assert needs_change(current, desired) is False
    # Another host still shows.
    moved = {**current, "source": "rtsp://<redacted>:<redacted>@10.0.0.6:554/s"}
    assert needs_change(moved, desired) is True
    # A path that lost its login too.
    assert needs_change({**desired, "source": "rtsp://10.0.0.5:554/s"}, desired)


def test_which_paths_hold_a_login() -> None:
    login = CameraLogin(user="viewer", password="p@ss")

    assert has_login(path_config(RTSP, "rtsp://h/s", login)) is True
    assert has_login(path_config(RTSP, "rtsp://h/s")) is False
    assert has_login(path_config(FILE, "a.mp4", login)) is False
