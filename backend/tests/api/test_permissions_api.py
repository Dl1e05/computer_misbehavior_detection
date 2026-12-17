"""The permission check on endpoints: 401, 403 and the denied-access audit."""

import logging
import uuid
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
from app.db.session import create_session_factory
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role
from app.main import create_app

PASSWORD = "correct-horse-battery"
INCIDENTS = "/test/incidents"  # needs INCIDENTS_VIEW: OP and HOS, not ADM
# needs CANDIDATE_VIEW: never the Administrator (T-AC-01)
PARTICIPANT = "/test/incidents/{incident_id}/participants/{participant_id}"


@pytest.fixture
async def sessions(
    migrated_db: Settings,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    """Real sessions with their own connections, as in the app.

    The rows are committed for real and removed after. A pool of ONE
    connection: a refused request must not need a second one, or a burst of
    them could drain the pool and stall the whole API.
    """
    engine = create_async_engine(
        migrated_db.database_url, pool_size=1, max_overflow=0, pool_timeout=2
    )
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

    async def participant(
        participant_id: str,
        user: Annotated[User, Depends(require(Permission.CANDIDATE_VIEW))],
    ) -> dict[str, str]:
        return {"participant": participant_id}

    app.add_api_route(INCIDENTS, incidents)
    app.add_api_route(PARTICIPANT, participant)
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
    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("audit broken")

    monkeypatch.setattr("app.api.deps.denied_entry", broken)
    admin = await token_for(Role.ADMINISTRATOR)

    with caplog.at_level(logging.ERROR, logger="app.api.deps"):
        response = await client.get(INCIDENTS, headers=bearer(admin))

    assert response.status_code == 403
    assert "denied attempt not saved" in caplog.text


async def test_denial_is_filed_under_the_object_in_the_path(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    token_for: TokenFor,
) -> None:
    # T-AC-01: "all entries for participant X" must show the attempt; the
    # participant is more specific than its incident.
    incident, participant = uuid.uuid4(), uuid.uuid4()
    path = PARTICIPANT.format(incident_id=incident, participant_id=participant)

    response = await client.get(
        path, headers=bearer(await token_for(Role.ADMINISTRATOR))
    )

    assert response.status_code == 403
    (entry,) = await denials(sessions)
    assert entry.object_type is AuditObjectType.PARTICIPANT
    assert entry.object_id == str(participant)
    assert entry.access_context["path"] == path


async def test_denial_keeps_no_id_that_is_not_one(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    token_for: TokenFor,
) -> None:
    # Path values are untrusted: a U+0000 (%00) or a non-UUID must neither
    # be stored as an id nor stop the entry from being saved.
    path = PARTICIPANT.format(incident_id="x", participant_id="not-an-id%00")

    response = await client.get(
        path, headers=bearer(await token_for(Role.ADMINISTRATOR))
    )

    assert response.status_code == 403
    (entry,) = await denials(sessions)
    assert entry.object_type is AuditObjectType.PARTICIPANT
    assert entry.object_id is None
    assert "\x00" not in entry.access_context["path"]


async def test_refused_requests_need_one_connection_each(
    client: AsyncClient,
    sessions: async_sessionmaker[AsyncSession],
    token_for: TokenFor,
) -> None:
    # The pool here has ONE connection. A refusal that needed a second one
    # would wait for itself until the pool timeout and lose its entry.
    admin = await token_for(Role.ADMINISTRATOR)

    responses = [await client.get(INCIDENTS, headers=bearer(admin)) for _ in range(3)]

    assert [response.status_code for response in responses] == [403] * 3
    assert len(await denials(sessions)) == 3
