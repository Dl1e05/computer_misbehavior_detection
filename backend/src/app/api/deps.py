"""Dependencies endpoints share: database session, settings, current user,
and the permission check.
"""

import logging
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import ApiError, request_id_of
from app.auth.permissions import Permission, denied_entry, has_permission
from app.auth.sessions import authenticate
from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.models import User
from app.db.session import get_session

logger = logging.getLogger(__name__)

# auto_error=False: a missing header becomes our own 401, not FastAPI's 403.
_bearer = HTTPBearer(auto_error=False)


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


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


class RequirePermission:
    """A dependency: the current user, if their role has the permission.

        user: Annotated[User, Depends(require(Permission.INCIDENT_TAKE))]

    A class rather than a closure, so tests can find every route's check
    (default deny, SRS §14.2). It needs CurrentUser first, so a missing token
    is a 401 before any role check: a stranger never learns whether a role
    would have been enough.
    """

    def __init__(self, permission: Permission) -> None:
        self.permission = permission

    async def __call__(
        self, user: CurrentUser, request: Request, session: SessionDep
    ) -> User:
        if has_permission(user.role, self.permission):
            return user
        # Read before the rollback below, which expires the loaded user.
        actor_id, actor_role = user.id, user.role
        try:
            # The request has only read so far: rolling back returns its one
            # connection, and the entry is saved in the same session. A
            # second session here would hold two connections per refused
            # request and could drain the pool under a burst of them.
            await session.rollback()
            session.add(
                denied_entry(
                    actor_id=actor_id,
                    actor_role=actor_role,
                    permission=self.permission,
                    method=request.method,
                    path=request.url.path,
                    path_params=request.path_params,
                    request_id=request_id_of(request),
                )
            )
            await session.commit()
        except Exception as error:
            # Refusing stays the answer even if the entry cannot be saved: a
            # broken audit must never turn a "no" into a "yes".
            logger.error(
                "denied attempt not saved (%s): user=%s permission=%s",
                describe(error),
                actor_id,
                self.permission.value,
            )
        raise ApiError(403, "FORBIDDEN", "Not allowed for your role.")


def require(permission: Permission) -> RequirePermission:
    return RequirePermission(permission)
