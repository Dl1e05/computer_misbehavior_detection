"""Who may use the media server: it asks the BE about every request
(MediaMTX authMethod http; SRS D-05, §14.2).

The media server sends each request's login, a browser's session token,
the action and the path (the camera code). The answer is yes or no; the
reason of a "no" is only logged.

Allowed:
- the backend's own login (MEDIA_SERVER_USER): clips (playback) and the
  control API;
- inside the media server's container: the test stream publishes, the
  healthcheck reads the control API, a camera path reads the test stream;
- a browser watching an enabled camera live (WebRTC), with a valid
  session of a user who may (cameras.live).

Everything else is refused, default deny. Cameras pulled by the media
server itself are not asked about: it opens them.
"""

import hmac
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import Permission, has_permission
from app.auth.sessions import authenticate
from app.db.models import Camera

# What MediaMTX says the request is (its "action").
PLAYBACK = "playback"
API = "api"
PUBLISH = "publish"
READ = "read"
WEBRTC = "webrtc"

# The backend's login may only do these.
BACKEND_ACTIONS = frozenset({PLAYBACK, API})
# Inside the media server's own container.
LOOPBACK = frozenset({"127.0.0.1", "::1"})
LOCAL_ACTIONS = frozenset({PUBLISH, READ, API})


class MediaRefusal(StrEnum):
    BAD_LOGIN = "BAD_LOGIN"
    NOT_ALLOWED = "NOT_ALLOWED"
    NO_SESSION = "NO_SESSION"
    FORBIDDEN = "FORBIDDEN"
    UNKNOWN_CAMERA = "UNKNOWN_CAMERA"
    CAMERA_DISABLED = "CAMERA_DISABLED"


@dataclass(frozen=True)
class MediaRequest:
    ip: str
    user: str
    password: str
    token: str
    action: str
    path: str
    protocol: str


@dataclass(frozen=True)
class MediaLogin:
    user: str
    password: str


async def check_media_access(
    session: AsyncSession,
    request: MediaRequest,
    *,
    backend: MediaLogin,
    session_key: str,
    now: datetime,
) -> MediaRefusal | None:
    """None if the request is allowed, else why not."""
    if request.user:
        # A login (basic auth): only the backend has one. MediaMTX also
        # copies its password into "token", so the login is looked at first.
        if not _same(request.user, backend.user) or not _same(
            request.password, backend.password
        ):
            return MediaRefusal.BAD_LOGIN
        if request.action not in BACKEND_ACTIONS:
            return MediaRefusal.NOT_ALLOWED
        return None
    if request.ip in LOOPBACK and request.action in LOCAL_ACTIONS:
        return None
    if request.action != READ or request.protocol != WEBRTC:
        return MediaRefusal.NOT_ALLOWED
    return await _live_view(session, request, session_key=session_key, now=now)


async def _live_view(
    session: AsyncSession, request: MediaRequest, *, session_key: str, now: datetime
) -> MediaRefusal | None:
    if not request.token:
        return MediaRefusal.NO_SESSION
    user = await authenticate(session, request.token, key=session_key, now=now)
    if user is None:
        return MediaRefusal.NO_SESSION
    if not has_permission(user.role, Permission.CAMERAS_LIVE):
        return MediaRefusal.FORBIDDEN
    enabled = await session.scalar(
        select(Camera.enabled).where(Camera.code == request.path)
    )
    if enabled is None:
        return MediaRefusal.UNKNOWN_CAMERA
    if not enabled:
        return MediaRefusal.CAMERA_DISABLED
    return None


def _same(given: str, expected: str) -> bool:
    # Constant time: the time taken must not tell how much of a guess was
    # right.
    return hmac.compare_digest(given.encode(), expected.encode())
