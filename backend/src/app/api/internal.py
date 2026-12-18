"""Routes for the stand's own services, never for browsers.

Outside /api/ on purpose: the proxy and the frontend pass on only /api/
and /media/, so nothing from outside reaches these (stand/Caddyfile,
frontend nginx). Not in the API docs either.
"""

import logging
from datetime import UTC, datetime

from fastapi import APIRouter, Response
from pydantic import BaseModel, ConfigDict

from app.api.deps import SessionDep, SettingsDep
from app.services.media_access import MediaLogin, MediaRequest, check_media_access

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal", include_in_schema=False)


class MediaAuthBody(BaseModel):
    """What MediaMTX sends (authHTTPAddress). Fields it may add later are
    ignored; a missing one is empty."""

    model_config = ConfigDict(extra="ignore")

    ip: str = ""
    user: str = ""
    password: str = ""
    token: str = ""
    action: str = ""
    path: str = ""
    protocol: str = ""


@router.post("/media/auth")
async def media_auth(
    body: MediaAuthBody, session: SessionDep, settings: SettingsDep
) -> Response:
    """2xx: allowed; anything else: refused (MediaMTX's rule)."""
    refusal = await check_media_access(
        session,
        MediaRequest(
            ip=body.ip,
            user=body.user,
            password=body.password,
            token=body.token,
            action=body.action,
            path=body.path,
            protocol=body.protocol,
        ),
        backend=MediaLogin(
            user=settings.media_server_user,
            password=settings.media_server_password.get_secret_value(),
        ),
        session_key=settings.session_signing_key.get_secret_value(),
        now=datetime.now(UTC),
    )
    if refusal is None:
        return Response(status_code=204)
    # The reason and what was asked only: never the login, token or path
    # (untrusted text). A client trying without a login first is normal.
    logger.info(
        "media access refused: %s (action %r, protocol %r)",
        refusal,
        body.action[:16],
        body.protocol[:16],
    )
    return Response(status_code=401)
