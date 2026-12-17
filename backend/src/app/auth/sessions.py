"""Login sessions: log in, check a token, log out (SRS §8.2, §14.1, OQ-14).

Server sessions: the client gets a random token once; the database keeps only
its HMAC, an expiry and a revoked mark. Nothing here commits: the caller
does, also after a failed login, so the failure count and its audit entry are
saved.
"""

import asyncio
import functools
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

from sqlalchemy import case, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password, verify_password
from app.config import Settings
from app.db.models import AuditEntry, AuthSession, User
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.services.realtime import announce_logout

# The longest login accepted anywhere (API body, create_user).
MAX_LOGIN_LENGTH = 128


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


@functools.cache
def _dummy_hash() -> str:
    # Checked when the login is unknown, so that answering takes as long as
    # a wrong password: otherwise the timing would tell which logins exist.
    # Made on first use, not on import: a hash costs as much as a login.
    return hash_password(secrets.token_urlsafe(16))


async def _password_matches(password: str, password_hash: str) -> bool:
    # Argon2 is slow on purpose (pure CPU). On the event loop it would stop
    # every other request while it runs, so it runs in a thread.
    return await asyncio.to_thread(verify_password, password, password_hash)


async def login(
    session: AsyncSession,
    login: str,
    password: str,
    *,
    policy: LoginPolicy,
    now: datetime,
    request_id: str | None = None,
) -> NewSession:
    """A new session, or LoginFailed. The caller commits in both cases.

    The user row is not locked while the password is checked: a lock held
    during the slow hash would queue tries for real logins only, and the
    timing would tell which logins exist. Counting and the final success
    are single UPDATEs instead, which stay correct for tries in parallel.
    """
    user = await session.scalar(select(User).where(User.login == login))
    # Always one slow hash check, whatever the case (see _dummy_hash).
    password_ok = await _password_matches(
        password, user.password_hash if user is not None else _dummy_hash()
    )

    if user is None:
        session.add(_failed_entry(None, LoginFailure.UNKNOWN_LOGIN, request_id))
        raise LoginFailed
    failure = _failure(user, password_ok, now)
    if failure is LoginFailure.BAD_PASSWORD:
        await _count_failure(session, user, policy, now)
    elif failure is None and not await _clear_failures(session, user, now):
        # Locked by a parallel try after we read the row.
        failure = LoginFailure.LOCKED
    if failure is not None:
        session.add(_failed_entry(user, failure, request_id))
        raise LoginFailed

    token = new_token()
    expires_at = now + policy.ttl
    session.add_all(
        [
            AuthSession(
                user_id=user.id,
                token_hash=token_hash(token, policy.key),
                # Both from `now`: the table requires expires_at > created_at,
                # which must not compare this host's clock with the
                # database's (two clocks can disagree).
                created_at=now,
                expires_at=expires_at,
            ),
            _user_entry(user, action="auth.login", request_id=request_id),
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


def _not_locked(now: datetime) -> Any:
    return or_(User.locked_until.is_(None), User.locked_until <= now)


async def _count_failure(
    session: AsyncSession, user: User, policy: LoginPolicy, now: datetime
) -> None:
    # One UPDATE, so tries in parallel are all counted: the database adds,
    # not Python. Reaching the limit locks the login and starts again at 0.
    reached = User.failed_logins + 1 >= policy.max_failures
    await session.execute(
        update(User)
        .where(User.id == user.id, _not_locked(now))
        .values(
            failed_logins=case((reached, 0), else_=User.failed_logins + 1),
            locked_until=case((reached, now + policy.lock), else_=User.locked_until),
            version=User.version + 1,
        )
        .execution_options(synchronize_session="fetch")
    )


async def _clear_failures(session: AsyncSession, user: User, now: datetime) -> bool:
    """Resets the count after a success; False if the login got locked."""
    cleared = await session.execute(
        update(User)
        .where(User.id == user.id, _not_locked(now))
        .values(failed_logins=0, locked_until=None, version=User.version + 1)
        .returning(User.id)
        .execution_options(synchronize_session="fetch")
    )
    return cleared.first() is not None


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


async def logout(
    session: AsyncSession,
    token: str,
    *,
    key: str,
    now: datetime,
    request_id: str | None = None,
) -> bool:
    """Revokes the session of this token; False if there is none to revoke."""
    found = (
        await session.execute(
            select(AuthSession, User)
            .join(User, User.id == AuthSession.user_id)
            .where(
                AuthSession.token_hash == token_hash(token, key),
                AuthSession.revoked_at.is_(None),
                # An expired session is over already: no "logged out now".
                AuthSession.expires_at > now,
            )
            .with_for_update(of=AuthSession)
        )
    ).first()
    if found is None:
        return False
    auth_session, user = found
    auth_session.revoked_at = now
    session.add(_user_entry(user, action="auth.logout", request_id=request_id))
    await session.flush()
    # Its realtime sockets close at once, not at the next heartbeat.
    await announce_logout(session, auth_session.token_hash)
    return True


def _user_entry(user: User, *, action: str, request_id: str | None) -> AuditEntry:
    return AuditEntry(
        actor_id=user.id,
        actor_role=user.role,
        action=action,
        object_type=AuditObjectType.USER,
        object_id=str(user.id),
        result=AuditResult.SUCCESS,
        access_context=audit_context(request_id),
    )


def _failed_entry(
    user: User | None, failure: LoginFailure, request_id: str | None
) -> AuditEntry:
    # Never the typed login of an unknown user: people often type their
    # password into the login field by mistake.
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action="auth.login_failed",
        object_type=AuditObjectType.USER,
        object_id=str(user.id) if user is not None else None,
        result=AuditResult.DENIED,
        reason=failure.value,
        access_context=audit_context(request_id),
    )
