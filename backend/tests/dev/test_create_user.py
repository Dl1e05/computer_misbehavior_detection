import threading
from collections.abc import AsyncIterator, Iterator

import pytest
from sqlalchemy import select

from app.auth.passwords import verify_password
from app.config import Settings
from app.db.models import User
from app.db.session import build_engine, create_session_factory
from app.dev import create_user
from app.domain.incident import Role

PASSWORD = "correct-horse-battery"


@pytest.fixture
def typed(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """What the user types at the two password prompts."""
    answers: list[str] = []
    monkeypatch.setattr("getpass.getpass", lambda prompt="": answers.pop(0))
    yield answers


@pytest.fixture
async def users(migrated_db: Settings) -> AsyncIterator[None]:
    # The command commits for real; remove what it created.
    yield
    engine = build_engine(migrated_db)
    async with create_session_factory(engine)() as session:
        for user in await session.scalars(select(User)):
            await session.delete(user)
        await session.commit()
    await engine.dispose()


async def stored_users(settings: Settings) -> list[User]:
    engine = build_engine(settings)
    try:
        async with create_session_factory(engine)() as session:
            return list(await session.scalars(select(User)))
    finally:
        await engine.dispose()


def run(argv: list[str]) -> None:
    # main() calls asyncio.run, which cannot run inside the test's own event
    # loop, so it gets a thread of its own, like a separate process would.
    errors: list[BaseException] = []

    def target() -> None:
        try:
            create_user.main(argv)
        except BaseException as error:  # SystemExit too
            errors.append(error)

    thread = threading.Thread(target=target)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]


@pytest.mark.usefixtures("users")
async def test_user_is_created_with_a_hashed_password(
    migrated_db: Settings, typed: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    typed.extend([PASSWORD, PASSWORD])

    run(["--login", "alice", "--role", "OPERATOR"])

    (user,) = await stored_users(migrated_db)
    assert user.login == "alice"
    assert user.role is Role.OPERATOR
    assert verify_password(PASSWORD, user.password_hash)
    out = capsys.readouterr().out
    assert out == "created user alice (OPERATOR)\n"
    assert PASSWORD not in out
    assert user.password_hash not in out


@pytest.mark.usefixtures("users")
async def test_existing_login_is_refused_clearly(
    migrated_db: Settings, typed: list[str]
) -> None:
    typed.extend([PASSWORD, PASSWORD, PASSWORD, PASSWORD])
    run(["--login", "alice", "--role", "OPERATOR"])

    with pytest.raises(SystemExit, match="already exists"):
        run(["--login", "alice", "--role", "ADMINISTRATOR"])
    assert len(await stored_users(migrated_db)) == 1


@pytest.mark.usefixtures("users")
async def test_different_repeat_is_refused(
    migrated_db: Settings, typed: list[str]
) -> None:
    typed.extend([PASSWORD, PASSWORD + "!"])

    with pytest.raises(SystemExit, match="do not match"):
        run(["--login", "alice", "--role", "OPERATOR"])
    assert await stored_users(migrated_db) == []


@pytest.mark.usefixtures("users")
async def test_short_password_is_refused_without_echoing_it(
    migrated_db: Settings, typed: list[str]
) -> None:
    typed.extend(["short-pass", "short-pass"])

    with pytest.raises(SystemExit) as stopped:
        run(["--login", "alice", "--role", "OPERATOR"])
    assert "at least" in str(stopped.value)
    assert "short-pass" not in str(stopped.value)
    assert await stored_users(migrated_db) == []


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(["--login", "bob", "--role", "JANITOR"], id="unknown role"),
        pytest.param(["--login", "   ", "--role", "OPERATOR"], id="blank login"),
        pytest.param(["--role", "OPERATOR"], id="no login"),
        pytest.param(
            ["--login", "bob", "--role", "OPERATOR", "--password", PASSWORD],
            id="password as argument",
        ),
    ],
)
def test_bad_arguments_stop_before_asking_for_a_password(
    typed: list[str], argv: list[str]
) -> None:
    # No answers prepared: asking for a password would fail the test.
    with pytest.raises(SystemExit):
        create_user.main(argv)


@pytest.mark.parametrize(
    "login",
    [
        pytest.param(" alice", id="space before"),
        pytest.param("alice ", id="space after"),
        pytest.param("a" * 129, id="too long"),
    ],
)
def test_login_that_could_never_log_in_is_refused(typed: list[str], login: str) -> None:
    # The endpoint compares logins exactly and allows 128 characters.
    with pytest.raises(SystemExit):
        create_user.main(["--login", login, "--role", "OPERATOR"])
