"""A camera's login from the backend's environment (domain.camera_logins)."""

from urllib.parse import urlsplit

import pytest

from app.domain.camera_logins import CameraLogin, LoginProblem, read_login, with_login


def test_the_login_is_read_from_the_named_variable() -> None:
    login = read_login("CAM_LOBBY", {"CAM_LOBBY": "viewer:s3cret"})

    assert login == CameraLogin(user="viewer", password="s3cret")


def test_the_password_may_hold_a_colon() -> None:
    login = read_login("CAM_LOBBY", {"CAM_LOBBY": "viewer:a:b:c"})

    assert login == CameraLogin(user="viewer", password="a:b:c")


@pytest.mark.parametrize(
    ("name", "environ", "problem"),
    [
        ("CAM_LOBBY", {}, LoginProblem.NOT_SET),
        ("CAM_LOBBY", {"CAM_LOBBY": ""}, LoginProblem.NOT_SET),
        ("CAM_LOBBY", {"CAM_LOBBY": "only-a-password"}, LoginProblem.MALFORMED),
        ("CAM_LOBBY", {"CAM_LOBBY": ":no-login"}, LoginProblem.MALFORMED),
        ("CAM_LOBBY", {"CAM_LOBBY": "no-password:"}, LoginProblem.MALFORMED),
        # A row from before the CAM_ rule: never one of the app's secrets.
        ("SESSION_SIGNING_KEY", {"SESSION_SIGNING_KEY": "a:b"}, LoginProblem.BAD_NAME),
        ("env:CAM_01", {"env:CAM_01": "a:b"}, LoginProblem.BAD_NAME),
    ],
)
def test_an_unusable_login(
    name: str, environ: dict[str, str], problem: LoginProblem
) -> None:
    assert read_login(name, environ) is problem


def test_the_password_is_never_in_a_repr() -> None:
    login = CameraLogin(user="viewer", password="hunter2")

    assert "hunter2" not in repr(login)
    assert "viewer" in repr(login)


def test_the_login_goes_into_the_address() -> None:
    source = with_login(
        "rtsp://10.0.0.5:554/Streaming/101?transport=tcp",
        CameraLogin(user="viewer", password="s3cret"),
    )

    assert source == "rtsp://viewer:s3cret@10.0.0.5:554/Streaming/101?transport=tcp"


def test_odd_characters_cannot_change_the_host() -> None:
    login = CameraLogin(user="a@b", password="p@ss/word:#?x")

    source = with_login("rtsps://cam.local/stream", login)
    parts = urlsplit(source)

    assert parts.hostname == "cam.local"
    assert parts.path == "/stream"
    assert parts.username == "a%40b"
    assert parts.password == "p%40ss%2Fword%3A%23%3Fx"
