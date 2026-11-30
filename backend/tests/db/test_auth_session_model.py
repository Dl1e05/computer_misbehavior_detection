import hashlib
import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, AuthSession, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role

# Far in the future: created_at is the database's now().
LATER = datetime(2999, 1, 1, tzinfo=UTC)


# What the service will store: a hash, never the token itself.
HASH = hashlib.sha256(b"session-1").hexdigest()


@pytest.fixture
async def user(db_session: AsyncSession) -> User:
    user = User(login="alice", password_hash="not-a-real-hash", role=Role.OPERATOR)
    db_session.add(user)
    await db_session.flush()
    return user


def make_session(user: User, **changes: object) -> AuthSession:
    session = AuthSession(user_id=user.id, token_hash=HASH, expires_at=LATER)
    for name, value in changes.items():
        setattr(session, name, value)
    return session


# Sessions


async def test_session_gets_database_defaults(
    db_session: AsyncSession, user: User
) -> None:
    session = make_session(user)
    db_session.add(session)
    await db_session.flush()
    await db_session.refresh(session)

    assert isinstance(session.id, uuid.UUID)
    assert session.revoked_at is None
    assert session.created_at.tzinfo is not None


async def test_token_hash_must_be_unique(db_session: AsyncSession, user: User) -> None:
    db_session.add_all([make_session(user), make_session(user)])
    with pytest.raises(IntegrityError, match="uq_auth_sessions_token_hash"):
        await db_session.flush()


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("plain-token", id="the token itself"),
        pytest.param(HASH.upper(), id="upper case"),
        pytest.param(HASH[:-1], id="too short"),
        pytest.param(HASH + "0", id="too long"),
    ],
)
async def test_only_a_hash_can_be_stored(
    db_session: AsyncSession, user: User, value: str
) -> None:
    # A plain token in the table would let a stolen backup log in.
    db_session.add(make_session(user, token_hash=value))
    with pytest.raises(IntegrityError, match="ck_auth_sessions_token_hash_sha256"):
        await db_session.flush()


async def test_session_must_expire_after_it_was_created(
    db_session: AsyncSession, user: User
) -> None:
    db_session.add(make_session(user, expires_at=datetime(2000, 1, 1, tzinfo=UTC)))
    with pytest.raises(IntegrityError, match="ck_auth_sessions_expires_after_created"):
        await db_session.flush()


async def test_session_needs_an_existing_user(db_session: AsyncSession) -> None:
    db_session.add(AuthSession(user_id=uuid.uuid4(), token_hash=HASH, expires_at=LATER))
    with pytest.raises(IntegrityError, match="fk_auth_sessions_user_id_users"):
        await db_session.flush()


async def test_sessions_are_removed_with_their_user(
    db_session: AsyncSession, user: User
) -> None:
    db_session.add(make_session(user))
    await db_session.flush()

    await db_session.execute(delete(User).where(User.id == user.id))

    assert (await db_session.scalars(select(AuthSession))).all() == []


async def test_app_role_can_use_sessions(db_session: AsyncSession) -> None:
    # Login and logout insert and update rows as the limited app login.
    allowed = await db_session.scalar(
        text(
            "SELECT has_table_privilege('app_runtime', 'auth_sessions', "
            "'SELECT, INSERT, UPDATE, DELETE')"
        )
    )
    assert allowed is True


# Login lock on users


async def test_new_user_has_no_failed_logins(
    db_session: AsyncSession, user: User
) -> None:
    await db_session.refresh(user)
    assert user.failed_logins == 0
    assert user.locked_until is None


async def test_failed_logins_cannot_be_negative(
    db_session: AsyncSession, user: User
) -> None:
    user.failed_logins = -1
    with pytest.raises(IntegrityError, match="ck_users_failed_logins_not_negative"):
        await db_session.flush()


async def test_lock_time_is_stored_with_its_time_zone(
    db_session: AsyncSession, user: User
) -> None:
    locked_until = datetime(2026, 11, 30, 12, 0, tzinfo=UTC)
    user.locked_until = locked_until
    await db_session.flush()
    await db_session.refresh(user)

    assert user.locked_until == locked_until
    assert user.locked_until.tzinfo is not None


# Audit object types


@pytest.mark.parametrize("object_type", list(AuditObjectType))
async def test_audit_accepts_every_object_type(
    db_session: AsyncSession, object_type: AuditObjectType
) -> None:
    # Autogenerate does not compare CHECK bodies, so an enum value added
    # without a migration would only show up here.
    db_session.add(
        AuditEntry(
            actor_id=None,
            actor_role=None,
            action="auth.login_failed",
            object_type=object_type,
            result=AuditResult.DENIED,
        )
    )
    await db_session.flush()


async def test_audit_refuses_an_unknown_object_type(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError, match="ck_audit_entries_auditobjecttype"):
        await db_session.execute(
            text(
                "INSERT INTO audit_entries (action, object_type, result) "
                "VALUES ('x', 'robot', 'SUCCESS')"
            )
        )
