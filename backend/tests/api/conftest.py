"""Shared by the API tests.

- `client`, `headers_for`: an app on the test's own session, rolled back
  after the test. Quick; enough for reads and successful changes.
- `live_client`, `live_headers_for`, `live_sessions`: real, committed rows,
  removed after. Needed where the app's own sessions matter: a refusal rolls
  the request's session back and must still save its audit entry, and two
  requests at once must really run in parallel.
"""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import User
from app.db.session import build_engine, create_session_factory, get_session
from app.domain.incident import Role
from app.main import create_app

PASSWORD = "correct-horse-battery"


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    app = create_app()

    # The test's own session: everything is rolled back after the test.
    # (A 403 rolls the request's session back too, so a test checking one
    # makes it its last request.)
    async def test_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = test_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


Headers = Callable[[Role], Awaitable[dict[str, str]]]


@pytest.fixture
def headers_for(db_session: AsyncSession, migrated_db: Settings) -> Headers:
    """Logs in a new user with this role; gives the Authorization header."""

    async def make(role: Role) -> dict[str, str]:
        login_name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        db_session.add(
            User(login=login_name, password_hash=hash_password(PASSWORD), role=role)
        )
        await db_session.flush()
        new = await login(
            db_session,
            login_name,
            PASSWORD,
            policy=LoginPolicy.from_settings(migrated_db),
            now=datetime.now(UTC),
        )
        return {"Authorization": f"Bearer {new.token}"}

    return make


Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def live_sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE cameras, users, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def live_client(live_sessions: Sessions) -> AsyncIterator[AsyncClient]:
    app = create_app()
    app.state.session_factory = live_sessions  # what the app's startup does
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.fixture
def live_headers_for(live_sessions: Sessions, migrated_db: Settings) -> Headers:
    """Logs in a new, committed user with this role."""

    async def make(role: Role) -> dict[str, str]:
        name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        async with live_sessions() as session:
            session.add(
                User(login=name, password_hash=hash_password(PASSWORD), role=role)
            )
            await session.flush()
            new = await login(
                session,
                name,
                PASSWORD,
                policy=LoginPolicy.from_settings(migrated_db),
                now=datetime.now(UTC),
            )
            await session.commit()
        return {"Authorization": f"Bearer {new.token}"}

    return make
