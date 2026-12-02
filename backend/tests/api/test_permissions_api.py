"""The permission check on endpoints: 401, 403 and the denied-access audit."""

import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Annotated

import pytest
from fastapi import Depends
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.api.deps import require
from app.auth.passwords import hash_password
from app.auth.permissions import Permission
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import AuditEntry, User
from app.db.session import build_engine, create_session_factory
from app.domain.audit import AuditResult
from app.domain.incident import Role
from app.main import create_app

PASSWORD = "correct-horse-battery"
INCIDENTS = "/test/incidents"  # needs INCIDENTS_VIEW: OP and HOS, not ADM


@pytest.fixture
async def sessions(
    migrated_db: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Real sessions with their own connections, as in the app.

    Not the test's rolled-back connection: there, every session would be a
    savepoint inside the request's, and closing the request's session would
    undo the denial too, which cannot happen in the app. So the rows are
    committed for real and removed after.
    """
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(text("TRUNCATE users, audit_entries CASCADE"))
        finally:
            await owner.dispose()


@pytest.fixture
async def client(
    sessions: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncClient]:
    app = create_app()

    async def incidents(
        user: Annotated[User, Depends(require(Permission.INCIDENTS_VIEW))],
    ) -> dict[str, str]:
        return {"login": user.login}

    app.add_api_route(INCIDENTS, incidents)
    # What the app's startup does (ASGITransport does not run it). No
    # overrides: each request gets its own session, closed without a commit
    # unless the endpoint commits, and a 403 never commits.
    app.state.session_factory = sessions
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


TokenFor = Callable[[Role], Awaitable[str]]


@pytest.fixture
def token_for(
    sessions: async_sessionmaker[AsyncSession], migrated_db: Settings
) -> TokenFor:
    """Creates a user with this role and logs them in; gives the token."""

    async def make(role: Role) -> str:
        async with sessions() as session:
            session.add(
                User(login=role.value, password_hash=hash_password(PASSWORD), role=role)
            )
            await session.flush()
            new = await login(
                session,
                role.value,
                PASSWORD,
                policy=LoginPolicy.from_settings(migrated_db),
                now=datetime.now(UTC),
            )
            await session.commit()
        return new.token

    return make


def bearer(value: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {value}"}


async def denials(sessions: async_sessionmaker[AsyncSession]) -> list[AuditEntry]:
    statement = select(AuditEntry).where(AuditEntry.action == "auth.denied")
    async with sessions() as session:
        return list(await session.scalars(statement))


@pytest.mark.parametrize(
    ("role", "status"),
    [
        (Role.OPERATOR, 200),
        (Role.HEAD_OF_SECURITY, 200),
        (Role.ADMINISTRATOR, 403),
    ],
)
async def test_role_decides(
    client: AsyncClient,
    token_for: TokenFor,
    role: Role,
    status: int,
) -> None:
    response = await client.get(INCIDENTS, headers=bearer(await token_for(role)))
    assert response.status_code == status


async def test_denied_attempt_is_refused_and_audited(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    token_for: TokenFor,
) -> None:
    response = await client.get(
        INCIDENTS + "?q=secret-filter",
        headers={
            **bearer(await token_for(Role.ADMINISTRATOR)),
            "X-Request-ID": "req-9",
        },
    )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"
    # Saved although the request's own session was rolled back (BE-FR-72).
    (entry,) = await denials(sessions)
    assert entry.result is AuditResult.DENIED
    assert entry.actor_role is Role.ADMINISTRATOR
    assert entry.reason == "FORBIDDEN"
    assert entry.access_context == {
        "permission": "incidents.view",
        "method": "GET",
        "path": INCIDENTS,  # without the query string
        "request_id": "req-9",
    }


async def test_allowed_request_writes_no_denial(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    token_for: TokenFor,
) -> None:
    await client.get(INCIDENTS, headers=bearer(await token_for(Role.OPERATOR)))
    assert await denials(sessions) == []


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no token"),
        pytest.param(bearer("made-up-token"), id="unknown token"),
    ],
)
async def test_no_login_is_a_401_before_any_role_check(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    headers: dict[str, str],
) -> None:
    # A stranger never learns whether a role would have been enough.
    response = await client.get(INCIDENTS, headers=headers)

    assert response.status_code == 401
    assert await denials(sessions) == []


async def test_broken_audit_still_refuses(
    client: AsyncClient,
    token_for: TokenFor,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A failing audit must never turn a "no" into a "yes" or a 500.
    async def broken(*args: object, **kwargs: object) -> None:
        raise ConnectionRefusedError

    monkeypatch.setattr("app.api.deps.record_denied", broken)
    admin = await token_for(Role.ADMINISTRATOR)

    with caplog.at_level(logging.ERROR, logger="app.api.deps"):
        response = await client.get(INCIDENTS, headers=bearer(admin))

    assert response.status_code == 403
    assert "denied attempt not saved" in caplog.text
