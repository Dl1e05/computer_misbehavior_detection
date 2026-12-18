import re
from enum import StrEnum
from urllib.parse import unquote, urlsplit


class CameraSourceType(StrEnum):
    """Where a camera's video comes from (SRS §12.2, ТЗ §12.1)."""

    RTSP = "rtsp"
    FILE = "file"


class CameraStatus(StrEnum):
    """Connection status reported by the media server (SRS §12.2, §13.3).

    Only the connection state. Whether a camera is switched on by the
    Administrator is Camera.enabled (BE-FR-60), the single source of truth;
    the SRS's proposed "disabled" status value is therefore not used.
    """

    ONLINE = "online"
    OFFLINE = "offline"
    ERROR = "error"


# Cameras take a login in many places, not only before the host: in the
# query (?user=admin&password=x), in the path (XMEye:
# /user=admin&password=x&channel=1.sdp), after ";" or "#", under short names
# (usr, psw). So any "name=" ANYWHERE whose name looks like a login is
# refused. A false alarm is a 400 the admin can see; a miss stores a password.
_LOGIN_NAMES = frozenset(
    {"user", "usr", "username", "user_name", "userid", "uid", "login", "account"}
    | {"key", "apikey", "api_key", "sig", "signature"}
)
_LOGIN_NAME_PARTS = ("pass", "pwd", "psw", "token", "secret", "auth", "cred")
_NAME_BEFORE_EQUALS = re.compile(r"([A-Za-z_][A-Za-z0-9_.-]*)\s*=")
_STREAM_SCHEMES = frozenset({"rtsp", "rtsps"})
# A secret reference is the NAME of a variable in the backend's environment,
# e.g. CAM_LOBBY_PASSWORD, never the password itself (§14.4); its value is
# the camera's "login:password" (camera_logins). Only CAM_ names: any other
# would let a camera's address carry one of the app's own secrets (say
# SESSION_SIGNING_KEY) to the media server.
SECRET_REF_PATTERN = re.compile(r"CAM_[A-Z0-9_]{1,124}")
# A file camera's video: a path inside the media server's videos folder
# (SRS §14, "restricted to a configured directory", proposed). Plain names
# only, so no "..", no absolute path, nothing a command could take as more
# than one argument (media_paths.path_config).
FILE_PATH_PATTERN = re.compile(
    r"[A-Za-z0-9_][A-Za-z0-9._-]{0,127}(?:/[A-Za-z0-9_][A-Za-z0-9._-]{0,127}){0,7}"
)


class SourceProblem(StrEnum):
    """Why a camera source is refused. The source itself is never repeated
    back: it may hold a password."""

    CREDENTIALS_IN_SOURCE = "CREDENTIALS_IN_SOURCE"
    INVALID_SOURCE = "INVALID_SOURCE"


def source_problem(
    source_type: CameraSourceType, source_ref: str
) -> SourceProblem | None:
    """What is wrong with this source, or None (SRS §8.3, BE-FR-58, BE-FR-59).

    A login inside the address would be stored in the Main DB and shown to
    anyone who can read the row, so it is refused: the password belongs to
    the backend's environment, named by `secret_ref`.
    """
    value = source_ref.strip()
    # Blank, padded, or U+0000 (which Postgres text cannot hold).
    if not value or value != source_ref or "\x00" in value:
        return SourceProblem.INVALID_SOURCE
    if _has_login(value):
        # Checked first, for any type: a login is refused wherever it is.
        return SourceProblem.CREDENTIALS_IN_SOURCE
    if source_type is CameraSourceType.FILE:
        # A path inside the media server's videos folder, not an address.
        if FILE_PATH_PATTERN.fullmatch(value) is None:
            return SourceProblem.INVALID_SOURCE
        return None
    try:
        parts = urlsplit(value)
        parts.port  # noqa: B018 - read only to check it: "x" or 99999 raises
    except ValueError:
        return SourceProblem.INVALID_SOURCE
    if parts.scheme.lower() not in _STREAM_SCHEMES or not parts.hostname:
        return SourceProblem.INVALID_SOURCE
    return None


def _has_login(value: str) -> bool:
    # Also as decoded: %40 is "@", %3D is "=".
    for text in {value, unquote(value)}:
        if "@" in text:
            return True
        for name in _NAME_BEFORE_EQUALS.findall(text):
            lowered = name.lower()
            if lowered in _LOGIN_NAMES or any(p in lowered for p in _LOGIN_NAME_PARTS):
                return True
    return False


def secret_ref_valid(secret_ref: str) -> bool:
    return SECRET_REF_PATTERN.fullmatch(secret_ref) is not None
