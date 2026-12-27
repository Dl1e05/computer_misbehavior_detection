"""Shared by the migration tests: a database of its own to migrate."""

import uuid
from collections.abc import Callable, Iterator

import pytest
from testcontainers.community.postgres import PostgresContainer

from app.config import Settings, get_settings

Psql = Callable[[str], str]


@pytest.fixture
def fresh_db(
    postgres_container: PostgresContainer,
    db_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[Psql]:
    """A database of its own in the test server, and psql on it."""
    name = f"migration_{uuid.uuid4().hex[:8]}"

    def psql(sql: str, database: str = name) -> str:
        code, output = postgres_container.get_wrapped_container().exec_run(
            ["psql", "-v", "ON_ERROR_STOP=1", "-At", "-U",
             postgres_container.username, "-d", database, "-c", sql]
        )  # fmt: skip
        assert code == 0, output.decode()
        return str(output.decode()).strip()

    psql(f"CREATE DATABASE {name}", postgres_container.dbname)
    monkeypatch.setenv("DB_NAME", name)
    get_settings.cache_clear()
    try:
        yield psql
    finally:
        get_settings.cache_clear()
        psql(f"DROP DATABASE {name} WITH (FORCE)", postgres_container.dbname)
