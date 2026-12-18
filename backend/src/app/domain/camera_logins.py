"""A camera's login, read from the backend's environment (SRS §14.4).

The camera row names a variable (camera_secrets.secret_ref, CAM_...); its
value is "login:password". The password is never stored in the database,
returned, or logged (BE-FR-58, T-SEC-01): it goes only into the address the
media server pulls the camera from, over the stand's internal network.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from urllib.parse import quote, urlsplit, urlunsplit

from app.domain.camera import secret_ref_valid


class LoginProblem(StrEnum):
    """Why a camera's login cannot be used; logged without the name."""

    BAD_NAME = "BAD_NAME"  # not a CAM_ name (a row older than the rule)
    NOT_SET = "NOT_SET"
    MALFORMED = "MALFORMED"  # not "login:password"


@dataclass(frozen=True)
class CameraLogin:
    user: str
    # Never in a repr, so never in a log line or a traceback by accident.
    password: str = field(repr=False)


def read_login(
    secret_ref: str, environ: Mapping[str, str]
) -> CameraLogin | LoginProblem:
    if not secret_ref_valid(secret_ref):
        return LoginProblem.BAD_NAME
    value = environ.get(secret_ref)
    if not value:
        return LoginProblem.NOT_SET
    # The login holds no ":" (RTSP does not allow one); the password may.
    user, colon, password = value.partition(":")
    if not colon or not user or not password:
        return LoginProblem.MALFORMED
    return CameraLogin(user=user, password=password)


def with_login(source: str, login: CameraLogin) -> str:
    """The RTSP address with the login in it, for the media server only.

    The stored address holds no login (camera.source_problem), so this
    only adds one. Both parts are percent-encoded: a password with "@" or
    "/" must not change the host.
    """
    parts = urlsplit(source)
    userinfo = f"{quote(login.user, safe='')}:{quote(login.password, safe='')}"
    return urlunsplit(parts._replace(netloc=f"{userinfo}@{parts.netloc}"))
