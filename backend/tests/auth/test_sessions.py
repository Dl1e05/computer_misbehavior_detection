import threading
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth import sessions
from app.auth.passwords import hash_password, verify_password
from app.auth.sessions import (
    LoginFailed,
    LoginPolicy,
    authenticate,
    login,
    logout,
    token_hash,
)
from app.config import get_settings
from app.db.models import AuditEntry, AuthSession, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role

# The real time, not a fixed date: created_at is the database's now(), and
# the table refuses a session that expires before it was created. A fixed
# date made every test fail once that date was more than 8 hours past.
NOW = datetime.now(UTC)
KEY = "test-session-key-0123456789abcdef"
POLICY = LoginPolicy(
    key=KEY,
    ttl=timedelta(hours=8),
    max_failures=3,
    lock=timedelta(minutes=15),
)
PASSWORD = "correct-horse-battery"
WRONG = "wrong-horse-battery!"


@pytest.fixture
async def alice(db_session: AsyncSession) -> User:
    user = User(
        login="alice", password_hash=hash_password(PASSWORD), role=Role.OPERATOR
    )
    db_session.add(user)
    await db_session.flush()
    return user


async def log_in(
    session: AsyncSession, password: str = PASSWORD, *, now: datetime = NOW
) -> sessions.NewSession:
    return await login(session, "alice", password, policy=POLICY, now=now)


async def fail(
    session: AsyncSession, login_name: str = "alice", password: str = WRONG
) -> None:
    with pytest.raises(LoginFailed):
        await login(session, login_name, password, policy=POLICY, now=NOW)


async def fresh(session: AsyncSession, user: User) -> User:
    """The user as the database has it: counts change there, by UPDATE."""
    await session.refresh(user)
    return user


async def audit(session: AsyncSession) -> list[AuditEntry]:
    statement = select(AuditEntry).order_by(AuditEntry.id)
    return list(await session.scalars(statement))


async def who(session: AsyncSession, token: str, now: datetime = NOW) -> User | None:
    return await authenticate(session, token, key=KEY, now=now)


# Logging in


async def test_login_gives_a_token_for_a_new_session(
    db_session: AsyncSession, alice: User
) -> None:
    new = await log_in(db_session)

    assert new.user.id == alice.id
    assert new.expires_at == NOW + timedelta(hours=8)
    (stored,) = await db_session.scalars(select(AuthSession))
    assert stored.user_id == alice.id
    assert stored.expires_at == new.expires_at
    assert stored.revoked_at is None
    (entry,) = await audit(db_session)
    assert (entry.action, entry.result) == ("auth.login", AuditResult.SUCCESS)
    assert entry.actor_id == alice.id
    assert entry.actor_role is Role.OPERATOR


async def test_only_the_tokens_hmac_is_stored(
    db_session: AsyncSession, alice: User
) -> None:
    # A stolen database copy must not contain a token that works.
    new = await log_in(db_session)

    (stored,) = await db_session.scalars(select(AuthSession))
    assert stored.token_hash == token_hash(new.token, KEY)
    assert new.token not in stored.token_hash


async def test_every_login_gets_its_own_token(
    db_session: AsyncSession, alice: User
) -> None:
    first, second = await log_in(db_session), await log_in(db_session)
    assert first.token != second.token
    assert len(first.token) >= 43  # 32 random bytes


async def test_successful_login_clears_earlier_failures(
    db_session: AsyncSession, alice: User
) -> None:
    await fail(db_session)
    await log_in(db_session)
    assert (await fresh(db_session, alice)).failed_logins == 0


# Failed logins


async def test_wrong_password_is_counted_and_audited(
    db_session: AsyncSession, alice: User
) -> None:
    await fail(db_session)

    assert (await fresh(db_session, alice)).failed_logins == 1
    assert list(await db_session.scalars(select(AuthSession))) == []
    (entry,) = await audit(db_session)
    assert entry.action == "auth.login_failed"
    assert entry.result is AuditResult.DENIED
    assert entry.reason == "BAD_PASSWORD"
    assert entry.object_type is AuditObjectType.USER
    assert entry.object_id == str(alice.id)
    assert entry.actor_id is None


@pytest.mark.usefixtures("alice")
async def test_unknown_login_is_audited_without_the_typed_login(
    db_session: AsyncSession,
) -> None:
    # People type their password into the login field by mistake.
    typed = "my-real-password-by-mistake"
    await fail(db_session, login_name=typed)

    (entry,) = await audit(db_session)
    assert entry.reason == "UNKNOWN_LOGIN"
    assert entry.object_id is None
    stored = repr(
        [getattr(entry, column) for column in AuditEntry.__table__.columns.keys()]
    )
    assert typed not in stored


async def test_unknown_login_checks_a_password_too(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Same slow work as a wrong password, so the time does not tell
    # which logins exist.
    checked: list[str] = []

    def spy(password: str, password_hash: str) -> bool:
        checked.append(password_hash)
        return verify_password(password, password_hash)

    monkeypatch.setattr("app.auth.sessions.verify_password", spy)
    await fail(db_session, login_name="nobody")

    (used,) = checked
    assert used.startswith("$argon2id$")


async def test_too_many_failures_lock_the_login(
    db_session: AsyncSession, alice: User
) -> None:
    for _ in range(3):
        await fail(db_session)

    assert (await fresh(db_session, alice)).locked_until == NOW + timedelta(minutes=15)
    assert (await fresh(db_session, alice)).failed_logins == 0
    # Locked: even the right password is refused, and the try is not counted.
    await fail(db_session, password=PASSWORD)
    assert (await fresh(db_session, alice)).failed_logins == 0
    assert (await audit(db_session))[-1].reason == "LOCKED"


async def test_lock_ends_after_its_time(db_session: AsyncSession, alice: User) -> None:
    for _ in range(3):
        await fail(db_session)

    with pytest.raises(LoginFailed):
        await log_in(db_session, now=NOW + timedelta(minutes=15) - timedelta(seconds=1))
    new = await log_in(db_session, now=NOW + timedelta(minutes=15))
    assert new.user.id == alice.id
    assert (await fresh(db_session, alice)).locked_until is None


async def test_disabled_user_cannot_log_in(
    db_session: AsyncSession, alice: User
) -> None:
    alice.active = False
    await db_session.flush()

    await fail(db_session, password=PASSWORD)
    assert (await audit(db_session))[-1].reason == "INACTIVE"


async def test_password_is_checked_without_locking_the_user(
    db_session: AsyncSession, alice: User
) -> None:
    # A lock held during the slow hash would queue tries for real logins
    # only, and the timing would tell which logins exist. Tries in parallel
    # are still all counted: the database adds, in one UPDATE.
    statements: list[str] = []

    def capture(*args: Any) -> None:
        statements.append(args[2])  # (connection, cursor, statement, ...)

    engine = (await db_session.connection()).sync_engine
    sa_event.listen(engine, "before_cursor_execute", capture)
    try:
        await fail(db_session)
    finally:
        sa_event.remove(engine, "before_cursor_execute", capture)

    (lookup,) = [sql for sql in statements if "WHERE users.login" in sql]
    assert "FOR UPDATE" not in lookup
    (count,) = [sql for sql in statements if sql.startswith("UPDATE users")]
    assert "failed_logins + " in count


async def test_password_check_runs_off_the_event_loop(
    db_session: AsyncSession, alice: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Argon2 is slow CPU work; on the event loop it would stop every other
    # request while it runs.
    threads: list[threading.Thread] = []

    def spy(password: str, password_hash: str) -> bool:
        threads.append(threading.current_thread())
        return verify_password(password, password_hash)

    monkeypatch.setattr("app.auth.sessions.verify_password", spy)
    await log_in(db_session)

    (thread,) = threads
    assert thread is not threading.main_thread()


def parallel_try(
    monkeypatch: pytest.MonkeyPatch,
    session: AsyncSession,
    user: User,
    *,
    password_ok: bool,
    **changes: object,
) -> None:
    """Another try changes the user row while this one checks its password.

    Only the database changes, not the object this try has already loaded:
    as another connection would.
    """

    async def check(password: str, password_hash: str) -> bool:
        await session.execute(
            update(User)
            .where(User.id == user.id)
            .values(**changes)
            .execution_options(synchronize_session=False)
        )
        return password_ok

    monkeypatch.setattr("app.auth.sessions._password_matches", check)


async def test_lock_set_during_the_check_wins(
    db_session: AsyncSession, alice: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The right password, but a parallel try locked the login meanwhile.
    parallel_try(
        monkeypatch,
        db_session,
        alice,
        password_ok=True,
        locked_until=NOW + timedelta(minutes=15),
    )

    await fail(db_session, password=PASSWORD)

    assert (await audit(db_session))[-1].reason == "LOCKED"
    assert list(await db_session.scalars(select(AuthSession))) == []


async def test_failures_in_parallel_are_all_counted(
    db_session: AsyncSession, alice: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A parallel try counted one failure meanwhile; adding in Python to the
    # value read before would lose it.
    parallel_try(monkeypatch, db_session, alice, password_ok=False, failed_logins=1)

    await fail(db_session)

    assert (await fresh(db_session, alice)).failed_logins == 2


async def test_failure_is_not_counted_once_locked_meanwhile(
    db_session: AsyncSession, alice: User, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Tries during a lock are never counted, also when the lock came after
    # this try read the row.
    locked_until = NOW + timedelta(minutes=15)
    parallel_try(
        monkeypatch, db_session, alice, password_ok=False, locked_until=locked_until
    )

    await fail(db_session)

    stored = await fresh(db_session, alice)
    assert stored.failed_logins == 0
    assert stored.locked_until == locked_until


async def test_audit_entries_carry_the_request_id(
    db_session: AsyncSession, alice: User
) -> None:
    # Links the entry to the response and the log lines (SRS §8.11).
    new = await login(
        db_session, "alice", PASSWORD, policy=POLICY, now=NOW, request_id="req-1"
    )
    with pytest.raises(LoginFailed):
        await login(
            db_session, "alice", WRONG, policy=POLICY, now=NOW, request_id="req-2"
        )
    await logout(db_session, new.token, key=KEY, now=NOW, request_id="req-3")

    contexts = [entry.access_context for entry in await audit(db_session)]
    assert contexts == [
        {"request_id": "req-1"},
        {"request_id": "req-2"},
        {"request_id": "req-3"},
    ]


# Checking a token


async def test_valid_token_gives_its_user(
    db_session: AsyncSession, alice: User
) -> None:
    new = await log_in(db_session)
    user = await who(db_session, new.token)
    assert user is not None
    assert user.id == alice.id


@pytest.mark.usefixtures("alice")
@pytest.mark.parametrize("token", ["", "made-up-token", "a" * 43])
async def test_unknown_token_gives_no_user(
    db_session: AsyncSession, token: str
) -> None:
    await log_in(db_session)
    assert await who(db_session, token) is None


async def test_token_expires(db_session: AsyncSession, alice: User) -> None:
    new = await log_in(db_session)

    assert await who(db_session, new.token, NOW + timedelta(hours=8, seconds=-1))
    assert await who(db_session, new.token, NOW + timedelta(hours=8)) is None


async def test_disabling_a_user_ends_their_sessions(
    db_session: AsyncSession, alice: User
) -> None:
    new = await log_in(db_session)
    alice.active = False
    await db_session.flush()

    assert await who(db_session, new.token) is None


async def test_role_is_read_on_every_check(
    db_session: AsyncSession, alice: User
) -> None:
    # A role change works at once, not after the session expires.
    new = await log_in(db_session)
    alice.role = Role.HEAD_OF_SECURITY
    await db_session.flush()

    user = await who(db_session, new.token)
    assert user is not None
    assert user.role is Role.HEAD_OF_SECURITY


async def test_token_needs_the_same_key(db_session: AsyncSession, alice: User) -> None:
    new = await log_in(db_session)
    other_key = "another-session-key-0123456789abcdef"
    assert await authenticate(db_session, new.token, key=other_key, now=NOW) is None


# Logging out


async def test_logout_ends_the_session(db_session: AsyncSession, alice: User) -> None:
    new = await log_in(db_session)
    later = NOW + timedelta(minutes=5)

    assert await logout(db_session, new.token, key=KEY, now=later)

    assert await who(db_session, new.token, later) is None
    (stored,) = await db_session.scalars(select(AuthSession))
    assert stored.revoked_at == later
    assert (await audit(db_session))[-1].action == "auth.logout"


async def test_logout_keeps_other_sessions(
    db_session: AsyncSession, alice: User
) -> None:
    # E.g. the same operator on a second screen.
    first, second = await log_in(db_session), await log_in(db_session)

    await logout(db_session, first.token, key=KEY, now=NOW)

    assert await who(db_session, second.token) is not None


async def test_logout_of_an_expired_session_does_nothing(
    db_session: AsyncSession, alice: User
) -> None:
    # It is over already: no false "logged out now" in the append-only audit.
    new = await log_in(db_session)
    expired = NOW + timedelta(hours=8)

    assert not await logout(db_session, new.token, key=KEY, now=expired)

    (stored,) = await db_session.scalars(select(AuthSession))
    assert stored.revoked_at is None
    assert [entry.action for entry in await audit(db_session)] == ["auth.login"]


@pytest.mark.usefixtures("alice")
async def test_logout_twice_or_with_an_unknown_token_does_nothing(
    db_session: AsyncSession,
) -> None:
    new = await log_in(db_session)
    await logout(db_session, new.token, key=KEY, now=NOW)

    assert not await logout(db_session, new.token, key=KEY, now=NOW)
    assert not await logout(db_session, "made-up-token", key=KEY, now=NOW)
    actions = [entry.action for entry in await audit(db_session)]
    assert actions.count("auth.logout") == 1


def test_policy_comes_from_settings() -> None:
    policy = LoginPolicy.from_settings(get_settings())
    assert policy.ttl == timedelta(hours=8)
    assert policy.max_failures == 5
    assert policy.lock == timedelta(minutes=15)
