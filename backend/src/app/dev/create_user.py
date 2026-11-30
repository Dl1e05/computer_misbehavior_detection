"""Creates a user for development and the demo (no user API exists yet).

    uv run python -m app.dev.create_user --login alice --role OPERATOR

The password is asked for, never passed as an argument: arguments end up in
the shell history and in the process list.
"""

import argparse
import asyncio
import getpass
import sys

from sqlalchemy.exc import IntegrityError

from app.auth.passwords import MIN_PASSWORD_LENGTH, hash_password
from app.config import get_settings
from app.db.models import User
from app.db.session import build_engine, create_session_factory
from app.domain.incident import Role


def _arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a user (development only).")
    parser.add_argument("--login", required=True)
    parser.add_argument("--role", required=True, choices=[role.value for role in Role])
    args = parser.parse_args(argv)
    # A login of spaces would look empty in every list.
    if not args.login.strip():
        parser.error("--login must not be empty")
    return args


def _ask_password() -> str:
    password = getpass.getpass(
        f"Password (at least {MIN_PASSWORD_LENGTH} characters): "
    )
    if getpass.getpass("Repeat: ") != password:
        sys.exit("passwords do not match")
    return password


async def _create(login: str, role: Role, password_hash: str) -> None:
    engine = build_engine(get_settings())
    try:
        async with create_session_factory(engine)() as session:
            session.add(User(login=login, password_hash=password_hash, role=role))
            await session.commit()
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> None:
    args = _arguments(argv)
    password = _ask_password()
    try:
        password_hash = hash_password(password)
    except ValueError as error:
        sys.exit(str(error))  # too short; the message names no password
    try:
        asyncio.run(_create(args.login, Role(args.role), password_hash))
    except IntegrityError:
        sys.exit(f"login {args.login!r} already exists")
    print(f"created user {args.login} ({args.role})")


if __name__ == "__main__":
    main()
