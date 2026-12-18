"""A camera's path in the media server (MediaMTX, OQ-18; SRS §12.2, D-05).

The path name is the camera code; ML events and clips use the same name.
An enabled camera has a path, a disabled one has none, so its video is
neither recorded nor shown. Recording comes from the media server's
pathDefaults (media/mediamtx.yml), the same for every camera.

Only the keys below are set; every path is compared and written with all
of them, so switching a camera between kinds leaves nothing behind.
"""

from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from app.domain.camera import CameraSourceType
from app.domain.camera_logins import CameraLogin, with_login

# Where file cameras' videos are, inside the media server's container
# (compose mounts it). A file camera's source is a path inside it.
VIDEOS_DIR = "/videos"

MANAGED_KEYS = ("source", "sourceOnDemand", "runOnInit", "runOnInitRestart")
# How the media server shows a login when a path is read back (checked
# against MediaMTX 1.22): never the real one.
REDACTED = "<redacted>"

# Path names the media server's own config uses (media/mediamtx.yml,
# stand/mediamtx.yml; a test keeps this in step) or gives a meaning: a
# camera named so would overwrite them, or delete them once disabled.
RESERVED_PATHS = frozenset({"all", "all_others", "test-pattern"})


def path_reserved(code: str) -> bool:
    """Whether a camera may not have this code (any letter case, so no
    near-copy of a reserved name either)."""
    return code.lower() in RESERVED_PATHS


def path_config(
    source_type: CameraSourceType, source: str, login: CameraLogin | None = None
) -> dict[str, Any]:
    """What the media server's path for this camera must hold.

    `source` is the camera's source as stored (no login in it; a file's
    path was checked to stay inside VIDEOS_DIR by camera.source_problem).
    A stream camera's login, if it has one, goes into its address here; a
    file needs none. The result may so hold a password: never log it.
    """
    if source_type is CameraSourceType.RTSP:
        # Pulled by the media server all the time, not when someone
        # watches: it records the ring buffer the clips are cut from.
        return {
            "source": source if login is None else with_login(source, login),
            "sourceOnDemand": False,
            "runOnInit": "",
            "runOnInitRestart": False,
        }
    # A video file, played in a loop as if it were a camera (SRS §13.1,
    # "Local video file", proposed). No shell runs this; the path holds
    # only plain names (camera.source_problem), so it is one argument.
    return {
        "source": "publisher",
        "sourceOnDemand": False,
        "runOnInit": (
            "ffmpeg -hide_banner -loglevel warning -re -stream_loop -1"
            f" -i {VIDEOS_DIR}/{source} -c copy"
            " -f rtsp -rtsp_transport tcp rtsp://localhost:$RTSP_PORT/$MTX_PATH"
        ),
        "runOnInitRestart": True,
    }


def needs_change(current: Mapping[str, Any], desired: Mapping[str, Any]) -> bool:
    """Whether the media server's path differs in a key we manage.

    A login is compared as the media server shows it (hidden), so a camera
    with one is not replaced on every sync; a new password therefore does
    not show here (see has_login).
    """
    shown = {**desired, "source": _as_shown(desired["source"])}
    return any(current.get(key) != shown[key] for key in MANAGED_KEYS)


def has_login(config: Mapping[str, Any]) -> bool:
    """Whether the path's address holds a login, which needs_change cannot
    see a change of."""
    return "@" in urlsplit(str(config["source"])).netloc


def _as_shown(source: str) -> str:
    parts = urlsplit(source)
    if "@" not in parts.netloc:
        return source
    host = parts.netloc.rsplit("@", 1)[1]
    return urlunsplit(parts._replace(netloc=f"{REDACTED}:{REDACTED}@{host}"))
