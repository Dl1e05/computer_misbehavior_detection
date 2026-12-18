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
        # Real addresses with harmless "name=" parts must still pass.
        (RTSP, "rtsp://10.0.0.5:554/Streaming/Channels/101?transportmode=unicast"),
        (RTSP, "rtsp://10.0.0.5/cam/realmonitor?channel=1&subtype=0"),
        (RTSP, "rtsp://10.0.0.5:554/h264?profile=1;fps=15"),
        (FILE, "lobby.mp4"),
        (FILE, "demo/fight_01.mp4"),
        (FILE, "a/b/c/d/e/f/g/h.mp4"),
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
        # Found by the review of PR #22: a login outside the query too.
        pytest.param(
            RTSP,
            "rtsp://10.0.0.5:554/user=admin&password=x&channel=1&stream=0.sdp",
            id="in the path (XMEye)",
        ),
        pytest.param(RTSP, "rtsp://h/stream;password=x", id="after ;"),
        pytest.param(RTSP, "rtsp://h/s?usr=admin&psw=x", id="short names"),
        pytest.param(RTSP, "rtsp://h/s?access_token=abc", id="access_token"),
        pytest.param(RTSP, "rtsp://h/s#password=x", id="in the fragment"),
        pytest.param(RTSP, "rtsp://h/s?channel=1;password=x", id="after a parameter"),
        pytest.param(RTSP, "rtsp://h/s?MyPassWord=x", id="name containing pass"),
        pytest.param(RTSP, "rtsp://admin%3Ax%40h/s", id="encoded @"),
        pytest.param(RTSP, "rtsp://h/s?password%3Dx", id="encoded ="),
        pytest.param(FILE, "user:pw@nas/share/a.mp4", id="file with a login"),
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
        pytest.param(RTSP, "rtsp://media:notaport/cam", id="port not a number"),
        pytest.param(RTSP, "rtsp://media:99999/cam", id="port too big"),
        pytest.param(RTSP, " rtsp://media/cam", id="padded"),
        pytest.param(RTSP, "rtsp://media/\x00", id="U+0000"),
        pytest.param(FILE, "rtsp://media/cam", id="address as a file"),
        pytest.param(FILE, "   ", id="blank"),
        # Only inside the media server's videos folder (§14, proposed).
        pytest.param(FILE, "/data/demo/fight.mp4", id="absolute path"),
        pytest.param(FILE, "../etc/passwd", id="up a folder"),
        pytest.param(FILE, "demo/../../x.mp4", id="up a folder inside"),
        pytest.param(FILE, "./x.mp4", id="dot folder"),
        pytest.param(FILE, ".hidden.mp4", id="hidden file"),
        pytest.param(FILE, "demo//x.mp4", id="empty folder name"),
        pytest.param(FILE, "demo/", id="a folder"),
        # It becomes part of a command: nothing that could split or add to it.
        pytest.param(FILE, "a.mp4 -f null -", id="space"),
        pytest.param(FILE, "-i.mp4", id="starts like an option"),
        pytest.param(FILE, "a.mp4;rm", id="semicolon"),
        pytest.param(FILE, "$HOME.mp4", id="dollar"),
        pytest.param(FILE, "a\\b.mp4", id="backslash"),
        pytest.param(FILE, "a/b/c/d/e/f/g/h/i.mp4", id="too deep"),
        pytest.param(FILE, "x" * 129, id="name too long"),
    ],
)
def test_invalid_source(source_type: CameraSourceType, source_ref: str) -> None:
    assert source_problem(source_type, source_ref) is SourceProblem.INVALID_SOURCE


@pytest.mark.parametrize("value", ["CAM_LOBBY_PASSWORD", "CAM_2", "CAM_X"])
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
        pytest.param("CAM_" + "A" * 125, id="too long"),
        # Only CAM_ names: never one of the app's own secrets.
        pytest.param("SESSION_SIGNING_KEY", id="an app secret"),
        pytest.param("DB_PASSWORD", id="the database password"),
        pytest.param("CAM_", id="prefix only"),
        pytest.param("CAMERA_X", id="other prefix"),
        pytest.param("C", id="too short"),
    ],
)
def test_secret_ref_that_is_not_a_name(value: str) -> None:
    assert not secret_ref_valid(value)


@pytest.mark.parametrize(
    "name",
    [
        *("user", "usr", "username", "user_name", "userid", "uid", "login"),
        *("account", "key", "apikey", "api_key", "sig", "signature"),
        *("password", "passwd", "pass", "pwd", "psw", "access_token", "token"),
        *("secret", "client_secret", "auth", "authorization", "cred", "credentials"),
    ],
)
def test_each_login_name_is_refused_alone(name: str) -> None:
    # One name per case: a pair like usr=..&psw=.. passes if either is known.
    source = f"rtsp://media/cam?channel=1&{name}=x"
    assert source_problem(RTSP, source) is SourceProblem.CREDENTIALS_IN_SOURCE
