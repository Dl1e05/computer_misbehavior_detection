"""Dependencies endpoints share: database session, settings, current user,
and the permission check.
"""

import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.errors import ApiError, request_id_of
from app.auth.permissions import Permission, has_permission, record_denied
from app.auth.sessions import authenticate
from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.models import User
from app.db.session import get_session, get_session_factory

logger = logging.getLogger(__name__)

# auto_error=False: a missing header becomes our own 401, not FastAPI's 403.
_bearer = HTTPBearer(auto_error=False)


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
SessionFactoryDep = Annotated[
    async_sessionmaker[AsyncSession], Depends(get_session_factory)
]


def bearer_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if credentials is None:
        raise ApiError(401, "UNAUTHENTICATED", "Login required.")
    return credentials.credentials


async def current_user(
    token: Annotated[str, Depends(bearer_token)],
    session: SessionDep,
    settings: SettingsDep,
) -> User:
    user = await authenticate(
        session,
        token,
        key=settings.session_signing_key.get_secret_value(),
        now=datetime.now(UTC),
    )
    if user is None:
        raise ApiError(401, "UNAUTHENTICATED", "Login required.")
    return user


CurrentUser = Annotated[User, Depends(current_user)]


def require(permission: Permission) -> Callable[..., Awaitable[User]]:
    """A dependency: the current user, if their role has this permission.

        user: Annotated[User, Depends(require(Permission.INCIDENT_TAKE))]

    It needs CurrentUser first, so a missing token is a 401 before any role
    check: a stranger never learns whether a role would have been enough.
    """

    async def check(
        user: CurrentUser, request: Request, sessions: SessionFactoryDep
    ) -> User:
        if has_permission(user.role, permission):
            return user
        try:
            await record_denied(
                sessions,
                user,
                permission,
                method=request.method,
                path=request.url.path,
                request_id=request_id_of(request),
            )
        except Exception as error:
            # Refusing stays the answer even if the entry cannot be saved: a
            # broken audit must never turn a "no" into a "yes".
            logger.error(
                "denied attempt not saved (%s): user=%s permission=%s",
                describe(error),
                user.id,
                permission.value,
            )
        raise ApiError(403, "FORBIDDEN", "Not allowed for your role.")

    return check
