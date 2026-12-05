"""Which camera sources and secret references are accepted (SRS §8.3, §14.4)."""

import pytest

from app.domain.camera import (
    CameraSourceType,
    SourceProblem,
    secret_ref_valid,
    source_problem,
)

RTSP = CameraSourceType.RTSP
FILE = CameraSourceType.FILE


@pytest.mark.parametrize(
    ("source_type", "source_ref"),
    [
        (RTSP, "rtsp://media-server/cam-01"),
        (RTSP, "rtsps://10.0.0.5:554/stream?channel=1"),
        (RTSP, "RTSP://MEDIA/cam"),
        (FILE, "videos/lobby.mp4"),
        (FILE, "/data/demo/fight.mp4"),
    ],
)
def test_accepted(source_type: CameraSourceType, source_ref: str) -> None:
    assert source_problem(source_type, source_ref) is None


@pytest.mark.parametrize(
    ("source_type", "source_ref"),
    [
        pytest.param(RTSP, "rtsp://admin:secret@10.0.0.5/s", id="user and password"),
        pytest.param(RTSP, "rtsp://admin@10.0.0.5/s", id="user only"),
        pytest.param(RTSP, "rtsp://h/s?user=admin&password=x", id="in the query"),
        pytest.param(RTSP, "rtsp://h/s?PWD=x", id="any case"),
        pytest.param(RTSP, "rtsp://h/s?token=x", id="token"),
        # A login is refused whatever the type says, before anything else.
        pytest.param(FILE, "rtsp://admin:secret@h/s", id="file type"),
    ],
)
def test_login_inside_the_source_is_refused(
    source_type: CameraSourceType, source_ref: str
) -> None:
    assert (
        source_problem(source_type, source_ref) is SourceProblem.CREDENTIALS_IN_SOURCE
    )


@pytest.mark.parametrize(
    ("source_type", "source_ref"),
    [
        pytest.param(RTSP, "http://media/cam", id="not a stream scheme"),
        pytest.param(RTSP, "rtsp:///cam", id="no host"),
        pytest.param(RTSP, "media/cam", id="no scheme"),
        pytest.param(RTSP, "rtsp://[bad/cam", id="cannot be parsed"),
        pytest.param(RTSP, " rtsp://media/cam", id="padded"),
        pytest.param(RTSP, "rtsp://media/\x00", id="U+0000"),
        pytest.param(FILE, "rtsp://media/cam", id="address as a file"),
        pytest.param(FILE, "   ", id="blank"),
    ],
)
def test_invalid_source(source_type: CameraSourceType, source_ref: str) -> None:
    assert source_problem(source_type, source_ref) is SourceProblem.INVALID_SOURCE


@pytest.mark.parametrize("value", ["CAM_LOBBY_PASSWORD", "C", "CAM_2"])
def test_secret_ref_names_a_variable(value: str) -> None:
    assert secret_ref_valid(value)


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("hunter2", id="a password"),
        pytest.param("cam_lobby_password", id="lower case"),
        pytest.param("2CAM", id="starts with a digit"),
        pytest.param("CAM-LOBBY", id="dash"),
        pytest.param("CAM LOBBY", id="space"),
        pytest.param("A" * 129, id="too long"),
    ],
)
def test_secret_ref_that_is_not_a_name(value: str) -> None:
    assert not secret_ref_valid(value)
