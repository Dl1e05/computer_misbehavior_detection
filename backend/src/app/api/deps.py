"""Dependencies endpoints share: database session, settings, current user."""

from datetime import UTC, datetime
from typing import Annotated

from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.errors import ApiError
from app.auth.sessions import authenticate
from app.config import Settings, get_settings
from app.db.models import User
from app.db.session import get_session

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
