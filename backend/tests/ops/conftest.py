"""A stand-like database of its own, and the stand's backup script run in
the stand's database image against it (stand/backup.sh)."""

import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml
from alembic import command
from alembic.config import Config
from testcontainers.community.postgres import PostgresContainer
from testcontainers.core.container import DockerContainer
from tests.conftest import (
    APP_DB_PASSWORD,
    APP_DB_USER,
    INIT_SCRIPT,
    REQUIRED_TEST_ENV,
)

from app.config import Settings, get_settings

BACKEND = Path(__file__).resolve().parents[2]
BACKUP_SCRIPT = BACKEND / "stand" / "backup.sh"


def stand_image(service: str) -> str:
    """The image (with its digest) a compose.yaml service runs."""
    image = yaml.safe_load((BACKEND / "compose.yaml").read_text())["services"][service][
        "image"
    ]
    assert isinstance(image, str)
    return image


DB_IMAGE = stand_image("database")


@dataclass(frozen=True)
class StandDb:
    container: PostgresContainer
    settings: Settings

    @property
    def network(self) -> tuple[str, str]:
        """Its network, and its address there, for another container."""
        wrapped = self.container.get_wrapped_container()
        wrapped.reload()
        [(name, network)] = wrapped.attrs["NetworkSettings"]["Networks"].items()
        address = network["IPAddress"]
        assert isinstance(address, str) and address
        return str(name), address

    def psql(self, sql: str) -> str:
        """Runs SQL as the schema owner; its output, tuples only."""
        code, output = self.container.get_wrapped_container().exec_run(
            [
                "psql",
                "-v",
                "ON_ERROR_STOP=1",
                "-At",
                "-U",
                self.container.username,
                "-d",
                self.container.dbname,
                "-c",
                sql,
            ]
        )
        assert code == 0, output.decode()
        return str(output.decode()).strip()


def start_db(owner: str = "test") -> PostgresContainer:
    """A stand-like instance; owner is its schema owner's login name."""
    container = PostgresContainer(image=DB_IMAGE, username=owner)
    container.start()
    code, output = container.get_wrapped_container().exec_run(
        ["sh", "-c", INIT_SCRIPT.read_text()],
        environment={"APP_DB_USER": APP_DB_USER, "APP_DB_PASSWORD": APP_DB_PASSWORD},
    )
    assert code == 0, output.decode()
    return container


def settings_for(container: PostgresContainer) -> Iterator[Settings]:
    # As tests/conftest.py's _test_settings, for a whole module.
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(Settings.model_config, "env_file", None)
        for field_name in Settings.model_fields:
            patch.delenv(field_name.upper(), raising=False)
        for name, value in REQUIRED_TEST_ENV.items():
            patch.setenv(name, value)
        patch.setenv("DB_HOST", container.get_container_host_ip())
        patch.setenv("DB_PORT", str(container.get_exposed_port(5432)))
        patch.setenv("DB_USER", APP_DB_USER)
        patch.setenv("DB_PASSWORD", APP_DB_PASSWORD)
        patch.setenv("DB_MIGRATION_USER", container.username)
        patch.setenv("DB_MIGRATION_PASSWORD", container.password)
        patch.setenv("DB_NAME", container.dbname)
        get_settings.cache_clear()
        yield get_settings()
    get_settings.cache_clear()


@pytest.fixture(scope="module")
def stand_db() -> Iterator[StandDb]:
    """A fresh, migrated database: what the stand's holds."""
    container = start_db()
    try:
        for settings in settings_for(container):
            command.upgrade(Config(BACKEND / "alembic.ini"), "head")
            yield StandDb(container, settings)
    finally:
        container.stop()


@dataclass(frozen=True)
class Run:
    code: int
    output: str


def start_backup(
    db: StandDb,
    into: Path,
    *args: str,
    env: dict[str, str] | None = None,
    init: bool = False,
    path: Path | None = None,
) -> DockerContainer:
    """stand/backup.sh in the stand's database image, as compose runs it:
    the owner's login in PG*, `into` as /backups, the host user's IDs.
    init: under docker's init, as the service; path: a folder of commands
    found first (/fake)."""
    network, address = db.network
    container = (
        DockerContainer(DB_IMAGE)
        .with_command(list(args))
        .with_volume_mapping(BACKUP_SCRIPT, "/usr/local/bin/backup.sh", "ro")
        .with_volume_mapping(into, "/backups", "rw")
        .with_kwargs(
            entrypoint=["sh", "/usr/local/bin/backup.sh"],
            user=f"{os.getuid()}:{os.getgid()}",
            network=network,
            init=init,
        )
    )
    if path is not None:
        container.with_volume_mapping(path, "/fake", "ro")
        container.with_env(
            "PATH", "/fake:/usr/lib/postgresql/17/bin:/usr/local/bin:/usr/bin:/bin"
        )
    login = {
        "PGHOST": address,
        "PGUSER": db.container.username,
        "PGPASSWORD": db.container.password,
        "PGDATABASE": db.container.dbname,
    }
    for name, value in (login | (env or {})).items():
        container.with_env(name, value)
    return container.start()


def run_backup(
    db: StandDb, into: Path, *args: str, env: dict[str, str] | None = None
) -> Run:
    """start_backup, waited for to the end."""
    container = start_backup(db, into, *args, env=env)
    try:
        wrapped = container.get_wrapped_container()
        code = wrapped.wait(timeout=120)["StatusCode"]
        return Run(int(code), wrapped.logs().decode())
    finally:
        container.stop()
