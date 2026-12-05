import re
from enum import StrEnum
from urllib.parse import parse_qs, urlsplit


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


# Query parameters some cameras take a login in, e.g. ?user=admin&password=x.
_CREDENTIAL_PARAMETERS = frozenset(
    {"user", "username", "login", "password", "passwd", "pass", "pwd", "token", "key"}
)
_STREAM_SCHEMES = frozenset({"rtsp", "rtsps"})
# A secret reference is the NAME of a variable in the media server's
# environment, e.g. CAM_LOBBY_PASSWORD; never the password itself (§14.4).
SECRET_REF_PATTERN = re.compile(r"[A-Z][A-Z0-9_]{0,127}")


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
    the media server's environment, named by `secret_ref`.
    """
    value = source_ref.strip()
    # Blank, padded, or U+0000 (which Postgres text cannot hold).
    if not value or value != source_ref or "\x00" in value:
        return SourceProblem.INVALID_SOURCE
    try:
        parts = urlsplit(value)
        query = parse_qs(parts.query, keep_blank_values=True)
    except ValueError:
        return SourceProblem.INVALID_SOURCE
    # Checked first, for any type: a login is refused wherever it is.
    if "@" in parts.netloc or _CREDENTIAL_PARAMETERS & {k.lower() for k in query}:
        return SourceProblem.CREDENTIALS_IN_SOURCE
    if source_type is CameraSourceType.RTSP:
        if parts.scheme.lower() not in _STREAM_SCHEMES or not parts.hostname:
            return SourceProblem.INVALID_SOURCE
    elif "://" in value:
        # A file is a path on the media server, not an address.
        return SourceProblem.INVALID_SOURCE
    return None


def secret_ref_valid(secret_ref: str) -> bool:
    return SECRET_REF_PATTERN.fullmatch(secret_ref) is not None
