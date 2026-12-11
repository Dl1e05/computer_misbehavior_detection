"""Login, logout and /me over HTTP (SRS §8.2, §14.1)."""

from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password
from app.auth.permissions import permissions_of
from app.db.models import AuditEntry, User
from app.db.session import get_session
from app.domain.incident import Role
from app.main import create_app

PASSWORD = "correct-horse-battery"
LOGIN = "/api/v1/auth/login"
LOGOUT = "/api/v1/auth/logout"
ME = "/api/v1/auth/me"


@pytest.fixture
async def alice(db_session: AsyncSession) -> User:
    user = User(
        login="alice", password_hash=hash_password(PASSWORD), role=Role.OPERATOR
    )
    db_session.add(user)
    await db_session.flush()
    return user


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    app = create_app()

    # The endpoints use the test's session, so their commits only release a
    # savepoint and the test still rolls everything back.
    async def test_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = test_session
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def log_in(client: AsyncClient, password: str = PASSWORD) -> Response:
    return await client.post(LOGIN, json={"login": "alice", "password": password})


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def token_of(client: AsyncClient) -> str:
    response = await log_in(client)
    assert response.status_code == 200, response.text
    token: str = response.json()["token"]
    return token


# Login


async def test_login_gives_a_token_that_opens_me(
    client: AsyncClient, alice: User
) -> None:
    response = await log_in(client)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"token", "expires_at", "user"}
    assert body["user"] == {
        "id": str(alice.id),
        "login": "alice",
        "role": "OPERATOR",
        "permissions": [p.value for p in permissions_of(Role.OPERATOR)],
    }

    me = await client.get(ME, headers=bearer(body["token"]))
    assert me.status_code == 200
    assert me.json() == body["user"]


@pytest.mark.usefixtures("alice")
@pytest.mark.parametrize(
    ("login", "password"),
    [
        pytest.param("alice", "wrong-horse-battery", id="wrong password"),
        pytest.param("nobody", PASSWORD, id="unknown login"),
    ],
)
async def test_failed_login_gives_one_answer_for_all(
    client: AsyncClient, login: str, password: str
) -> None:
    # The same status, code and message, so nobody learns which logins exist.
    response = await client.post(LOGIN, json={"login": login, "password": password})

    assert response.status_code == 401
    error = response.json()["error"]
    assert error["code"] == "INVALID_CREDENTIALS"
    assert error["message"] == "Wrong login or password."
    assert password not in response.text


async def test_failed_login_is_saved_although_the_answer_is_an_error(
    client: AsyncClient, db_session: AsyncSession, alice: User
) -> None:
    # Rolled back with the error, the lock could never happen.
    await log_in(client, password="wrong-horse-battery")

    await db_session.refresh(alice)
    assert alice.failed_logins == 1
    (entry,) = await db_session.scalars(select(AuditEntry))
    assert entry.action == "auth.login_failed"


async def test_repeated_failures_lock_the_login(
    client: AsyncClient, alice: User
) -> None:
    for _ in range(5):  # LOGIN_MAX_FAILURES default
        await log_in(client, password="wrong-horse-battery")

    response = await log_in(client)  # right password, but locked
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_CREDENTIALS"


@pytest.mark.usefixtures("alice")
@pytest.mark.parametrize(
    "body",
    [
        pytest.param({"login": "alice"}, id="no password"),
        pytest.param({"login": "alice", "password": ""}, id="empty password"),
        pytest.param(
            {"login": "alice", "password": "x" * 1025}, id="password too long"
        ),
        pytest.param({"login": "", "password": PASSWORD}, id="empty login"),
        pytest.param({"login": "alice", "password": 12345}, id="not a string"),
    ],
)
async def test_bad_login_body_is_a_validation_error(
    client: AsyncClient, body: dict[str, object]
) -> None:
    response = await client.post(LOGIN, json=body)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert "x" * 1025 not in response.text


# /me and the bearer token


@pytest.mark.parametrize(
    "headers",
    [
        pytest.param({}, id="no header"),
        pytest.param(bearer("made-up-token"), id="unknown token"),
        pytest.param({"Authorization": "Basic YWxpY2U6eA=="}, id="not bearer"),
        pytest.param({"Authorization": "Bearer"}, id="no token"),
    ],
)
async def test_me_needs_a_valid_token(
    client: AsyncClient, headers: dict[str, str]
) -> None:
    response = await client.get(ME, headers=headers)

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


async def test_disabled_user_is_logged_out_at_once(
    client: AsyncClient, db_session: AsyncSession, alice: User
) -> None:
    token = await token_of(client)
    alice.active = False
    await db_session.flush()

    assert (await client.get(ME, headers=bearer(token))).status_code == 401


async def test_role_change_shows_at_once(
    client: AsyncClient, db_session: AsyncSession, alice: User
) -> None:
    token = await token_of(client)
    alice.role = Role.HEAD_OF_SECURITY
    await db_session.flush()

    response = await client.get(ME, headers=bearer(token))
    assert response.json()["role"] == "HEAD_OF_SECURITY"


# Logout


@pytest.mark.usefixtures("alice")
async def test_logout_ends_the_token(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    token = await token_of(client)

    response = await client.post(LOGOUT, headers=bearer(token))
    # The requests share the test's session; rolling back what was not
    # committed shows whether the logout was really saved.
    await db_session.rollback()

    assert response.status_code == 204
    assert response.content == b""
    assert (await client.get(ME, headers=bearer(token))).status_code == 401


@pytest.mark.usefixtures("alice")
async def test_logout_twice_is_not_an_error(client: AsyncClient) -> None:
    token = await token_of(client)
    await client.post(LOGOUT, headers=bearer(token))

    assert (await client.post(LOGOUT, headers=bearer(token))).status_code == 204


async def test_logout_needs_a_token(client: AsyncClient) -> None:
    response = await client.post(LOGOUT)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"


@pytest.mark.usefixtures("alice")
async def test_password_and_hash_never_leave_the_server(
    client: AsyncClient,
) -> None:
    token = await token_of(client)
    responses = [
        await log_in(client),
        await log_in(client, password="wrong-horse-battery"),
        await client.get(ME, headers=bearer(token)),
    ]
    for response in responses:
        assert PASSWORD not in response.text
        assert "argon2" not in response.text
        assert "password_hash" not in response.text


@pytest.mark.usefixtures("alice")
@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        pytest.param("GET", ME, None, id="me without token"),
        pytest.param("POST", LOGOUT, None, id="logout without token"),
        pytest.param(
            "POST", LOGIN, {"login": "alice", "password": "wrong-horse"}, id="login"
        ),
    ],
)
async def test_every_401_names_the_bearer_scheme(
    client: AsyncClient, method: str, path: str, body: dict[str, str] | None
) -> None:
    # HTTP requires it on a 401 (RFC 6750).
    response = await client.request(method, path, json=body)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "Bearer"


async def test_login_audit_carries_the_request_id(
    client: AsyncClient, db_session: AsyncSession, alice: User
) -> None:
    response = await client.post(
        LOGIN,
        json={"login": "alice", "password": PASSWORD},
        headers={"X-Request-ID": "frontend-7"},
    )

    assert response.headers["X-Request-ID"] == "frontend-7"
    (entry,) = await db_session.scalars(select(AuditEntry))
    assert entry.access_context == {"request_id": "frontend-7"}


@pytest.mark.parametrize("role", list(Role))
async def test_me_lists_the_roles_permissions(
    client: AsyncClient, db_session: AsyncSession, role: Role
) -> None:
    db_session.add(
        User(login="someone", password_hash=hash_password(PASSWORD), role=role)
    )
    await db_session.flush()
    logged_in = await client.post(
        LOGIN, json={"login": "someone", "password": PASSWORD}
    )
    token = logged_in.json()["token"]

    permissions = (await client.get(ME, headers=bearer(token))).json()["permissions"]

    assert permissions == [p.value for p in permissions_of(role)]
    # Also right after login, so the UI needs no second call.
    assert logged_in.json()["user"]["permissions"] == permissions
    # Sorted: the same answer on every call.
    assert permissions == sorted(permissions)


async def test_administrator_is_shown_no_identification_permission(
    client: AsyncClient, db_session: AsyncSession
) -> None:
    # BE-FR-71, seen from the API.
    db_session.add(
        User(
            login="admin",
            password_hash=hash_password(PASSWORD),
            role=Role.ADMINISTRATOR,
        )
    )
    await db_session.flush()
    response = await client.post(LOGIN, json={"login": "admin", "password": PASSWORD})

    permissions = response.json()["user"]["permissions"]
    assert permissions
    assert not [p for p in permissions if p.startswith("identification.")]
    assert "incidents.view" not in permissions
