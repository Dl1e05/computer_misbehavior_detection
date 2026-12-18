"""Login, logout and the current user (SRS §8.2)."""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.deps import CurrentUser, SessionDep, SettingsDep, bearer_token
from app.api.errors import ApiError, request_id_of
from app.api.rate_limits import RateLimitsDep, check, client_address
from app.auth import sessions
from app.auth.permissions import Permission, permissions_of
from app.auth.sessions import MAX_LOGIN_LENGTH, LoginFailed, LoginPolicy
from app.db.models import User
from app.domain.incident import Role

router = APIRouter(prefix="/auth", tags=["auth"])


class LoginRequest(BaseModel):
    login: str = Field(min_length=1, max_length=MAX_LOGIN_LENGTH)
    # A limit, so a 10 MB "password" cannot keep Argon2 busy (abuse).
    password: str = Field(min_length=1, max_length=1024)


class UserOut(BaseModel):
    """What the client may know about a user: never the hash or the lock."""

    id: uuid.UUID
    login: str
    role: Role
    # For the UI only (SRS §8.2): which buttons to show. The server checks
    # every request again.
    permissions: list[Permission]

    @classmethod
    def of(cls, user: User) -> "UserOut":
        return cls(
            id=user.id,
            login=user.login,
            role=user.role,
            permissions=permissions_of(user.role),
        )


class LoginResponse(BaseModel):
    token: str
    expires_at: datetime
    user: UserOut


@router.post("/login")
async def login_endpoint(
    body: LoginRequest,
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
    limits: RateLimitsDep,
) -> LoginResponse:
    # Every attempt counts, a good one too (§14.8). Checked before the
    # password: a refused attempt costs no Argon2 work and no audit entry.
    address = client_address(request)
    name = body.login.casefold()
    check(
        request,
        "login",
        limits.login_per_address.wait(address),
        limits.login_per_name.wait(name),
    )
    limits.login_per_address.hit(address)
    limits.login_per_name.hit(name)
    try:
        new = await sessions.login(
            session,
            body.login,
            body.password,
            policy=LoginPolicy.from_settings(settings),
            now=datetime.now(UTC),
            request_id=request_id_of(request),
        )
    except LoginFailed:
        # Saved although the answer is an error: the failure count (and so
        # the lock) and the audit entry must not be rolled back.
        await session.commit()
        raise ApiError(401, "INVALID_CREDENTIALS", "Wrong login or password.") from None
    await session.commit()
    return LoginResponse(
        token=new.token, expires_at=new.expires_at, user=UserOut.of(new.user)
    )


@router.post("/logout", status_code=204)
async def logout_endpoint(
    token: Annotated[str, Depends(bearer_token)],
    request: Request,
    session: SessionDep,
    settings: SettingsDep,
) -> None:
    # 204 also when the session was already gone: the client is logged out
    # either way.
    await sessions.logout(
        session,
        token,
        key=settings.session_signing_key.get_secret_value(),
        now=datetime.now(UTC),
        request_id=request_id_of(request),
    )
    await session.commit()


@router.get("/me")
async def me(user: CurrentUser) -> UserOut:
    return UserOut.of(user)
