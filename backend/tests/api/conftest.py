"""Shared by the API tests: an app on the test's session, and logins."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import User
from app.db.session import get_session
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
