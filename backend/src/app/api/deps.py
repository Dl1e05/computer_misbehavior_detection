"""Dependencies endpoints share: database session, settings, current user,
and the permission check.
"""

import hmac
import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import ApiError, request_id_of
from app.archive.storage import ClipStorage
from app.auth.permissions import (
    Permission,
    denied_entry,
    has_permission,
    permission_names,
)
from app.auth.sessions import authenticate
from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.models import AuditEntry, User
from app.db.session import get_session

logger = logging.getLogger(__name__)

# auto_error=False: a missing header becomes our own 401, not FastAPI's 403.
_bearer = HTTPBearer(auto_error=False)


SessionDep = Annotated[AsyncSession, Depends(get_session)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def get_clip_storage(request: Request) -> ClipStorage:
    # One client (and its connection pool) per process, made at startup.
    storage: ClipStorage = request.app.state.clip_storage
    return storage


ClipStorageDep = Annotated[ClipStorage, Depends(get_clip_storage)]


def bearer_token(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    if credentials is None:
        raise ApiError(401, "UNAUTHENTICATED", "Login required.")
    return credentials.credentials


async def require_ml_service(
    token: Annotated[str, Depends(bearer_token)], settings: SettingsDep
) -> None:
    """Lets only the ML service in (SVC-ML, SRS §8.3), never a user.

    Its token is compared in constant time: a byte-by-byte compare would
    tell an attacker, by its timing, how much of a guess was right. A user's
    session token is not this token, so it gets the same 401.
    """
    expected = settings.ml_service_token.get_secret_value()
    if not hmac.compare_digest(token.encode(), expected.encode()):
        raise ApiError(401, "UNAUTHENTICATED", "Login required.")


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

    With several permissions, any one of them is enough: for an endpoint
    whose answer depends on which one the role has (e.g. /diagnostics).

    A class rather than a closure, so tests can find every route's check
    (default deny, SRS §14.2). It needs CurrentUser first, so a missing token
    is a 401 before any role check: a stranger never learns whether a role
    would have been enough.
    """

    def __init__(self, permission: Permission, *others: Permission) -> None:
        self.permissions = (permission, *others)

    async def __call__(
        self, user: CurrentUser, request: Request, session: SessionDep
    ) -> User:
        if any(has_permission(user.role, p) for p in self.permissions):
            return user
        # Read before save_refusal's rollback, which expires the loaded user.
        actor_id, actor_role = user.id, user.role
        await save_refusal(
            session,
            lambda: denied_entry(
                actor_id=actor_id,
                actor_role=actor_role,
                permissions=self.permissions,
                method=request.method,
                path=request.url.path,
                path_params=request.path_params,
                request_id=request_id_of(request),
            ),
            what="denied attempt",
            context=(
                f"user={actor_id} permission={permission_names(self.permissions)}"
            ),
        )
        raise ApiError(403, "FORBIDDEN", "Not allowed for your role.")


def require(permission: Permission, *others: Permission) -> RequirePermission:
    return RequirePermission(permission, *others)


async def save_refusal(
    session: AsyncSession,
    build: Callable[[], AuditEntry],
    *,
    what: str,
    context: str,
) -> None:
    """Saves the audit entry of a refused request; never raises.

    The request's own session is rolled back first: nothing of the refused
    work may be saved, and the rollback returns its one connection. A second
    session would hold two connections per refused request and could drain
    the pool under a burst of them. `build` runs inside the protection, so
    even a broken entry cannot turn the refusal into a 500. Read every value
    of a loaded row before calling: the rollback expires them.
    """
    try:
        await session.rollback()
        session.add(build())
        await session.commit()
    except Exception as error:
        # Refusing stays the answer even if the entry cannot be saved: a
        # broken audit must never turn a "no" into a "yes".
        logger.error("%s not saved (%s): %s", what, describe(error), context)
