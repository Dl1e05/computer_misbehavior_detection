"""Login sessions: log in, check a token, log out (SRS §8.2, §14.1, OQ-14).

Server sessions: the client gets a random token once; the database keeps only
its HMAC, an expiry and a revoked mark. Nothing here commits: the caller
does, also after a failed login, so the failure count and its audit entry are
saved.
"""

import hashlib
import hmac
import secrets
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password, verify_password
from app.config import Settings
from app.db.models import AuditEntry, AuthSession, User
from app.domain.audit import AuditObjectType, AuditResult

# Checked when the login is unknown, so that answering takes as long as a
# wrong password: otherwise the timing would tell which logins exist.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


class LoginFailure(StrEnum):
    """Why a login failed. Only the audit log sees it, never the client."""

    UNKNOWN_LOGIN = "UNKNOWN_LOGIN"
    BAD_PASSWORD = "BAD_PASSWORD"  # noqa: S105 - a reason code, not a password
    LOCKED = "LOCKED"
    INACTIVE = "INACTIVE"


class LoginFailed(Exception):
    """Wrong login, wrong password, locked or disabled: one answer for all."""


@dataclass(frozen=True)
class LoginPolicy:
    """The settings a login uses."""

    key: str
    ttl: timedelta
    max_failures: int
    lock: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> "LoginPolicy":
        return cls(
            key=settings.session_signing_key.get_secret_value(),
            ttl=timedelta(seconds=settings.session_ttl_seconds),
            max_failures=settings.login_max_failures,
            lock=timedelta(seconds=settings.login_lock_seconds),
        )


@dataclass(frozen=True)
class NewSession:
    token: str
    expires_at: datetime
    user: User


def new_token() -> str:
    # 32 random bytes: impossible to guess. Shown to the client once.
    return secrets.token_urlsafe(32)


def token_hash(token: str, key: str) -> str:
    # HMAC with SESSION_SIGNING_KEY: a stolen database copy alone cannot turn
    # a hash back into a working token, or make new ones.
    return hmac.new(key.encode(), token.encode(), hashlib.sha256).hexdigest()


async def login(
    session: AsyncSession,
    login: str,
    password: str,
    *,
    policy: LoginPolicy,
    now: datetime,
) -> NewSession:
    """A new session, or LoginFailed. The caller commits in both cases."""
    # Locked: two wrong passwords at the same moment must both be counted.
    user = await session.scalar(
        select(User).where(User.login == login).with_for_update()
    )
    # Always one slow hash check, whatever the case (see _DUMMY_HASH).
    password_ok = verify_password(
        password, user.password_hash if user is not None else _DUMMY_HASH
    )

    if user is None:
        session.add(_login_failed_entry(None, LoginFailure.UNKNOWN_LOGIN))
        raise LoginFailed
    failure = _failure(user, password_ok, now)
    if failure is not None:
        if failure is LoginFailure.BAD_PASSWORD:
            _count_failure(user, policy, now)
        session.add(_login_failed_entry(user, failure))
        raise LoginFailed

    user.failed_logins = 0
    user.locked_until = None
    token = new_token()
    expires_at = now + policy.ttl
    session.add_all(
        [
            AuthSession(
                user_id=user.id,
                token_hash=token_hash(token, policy.key),
                expires_at=expires_at,
            ),
            _user_entry(user, action="auth.login"),
        ]
    )
    await session.flush()
    return NewSession(token=token, expires_at=expires_at, user=user)


def _failure(user: User, password_ok: bool, now: datetime) -> LoginFailure | None:
    # Before the password: while locked, even the right one is refused, and
    # tries are not counted (or an attacker could keep the lock forever).
    if user.locked_until is not None and user.locked_until > now:
        return LoginFailure.LOCKED
    if not password_ok:
        return LoginFailure.BAD_PASSWORD
    if not user.active:
        return LoginFailure.INACTIVE
    return None


def _count_failure(user: User, policy: LoginPolicy, now: datetime) -> None:
    user.failed_logins += 1
    if user.failed_logins >= policy.max_failures:
        user.locked_until = now + policy.lock
        user.failed_logins = 0


async def authenticate(
    session: AsyncSession, token: str, *, key: str, now: datetime
) -> User | None:
    """The user of a valid session, read fresh (so is the role), or None."""
    return await session.scalar(
        select(User)
        .join(AuthSession, AuthSession.user_id == User.id)
        .where(
            AuthSession.token_hash == token_hash(token, key),
            AuthSession.revoked_at.is_(None),
            AuthSession.expires_at > now,
            # A disabled account loses its sessions at once (SRS §14.1).
            User.active.is_(True),
        )
    )


async def logout(session: AsyncSession, token: str, *, key: str, now: datetime) -> bool:
    """Revokes the session of this token; False if there is none to revoke."""
    found = await session.scalar(
        select(AuthSession)
        .where(
            AuthSession.token_hash == token_hash(token, key),
            AuthSession.revoked_at.is_(None),
        )
        .with_for_update()
    )
    if found is None:
        return False
    found.revoked_at = now
    user = await session.get_one(User, found.user_id)
    session.add(_user_entry(user, action="auth.logout"))
    await session.flush()
    return True


def _user_entry(user: User, *, action: str) -> AuditEntry:
    return AuditEntry(
        actor_id=user.id,
        actor_role=user.role,
        action=action,
        object_type=AuditObjectType.USER,
        object_id=str(user.id),
        result=AuditResult.SUCCESS,
    )


def _login_failed_entry(user: User | None, failure: LoginFailure) -> AuditEntry:
    # Never the typed login of an unknown user: people often type their
    # password into the login field by mistake.
    user_id: uuid.UUID | None = user.id if user is not None else None
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action="auth.login_failed",
        object_type=AuditObjectType.USER,
        object_id=str(user_id) if user_id is not None else None,
        result=AuditResult.DENIED,
        reason=failure.value,
    )
