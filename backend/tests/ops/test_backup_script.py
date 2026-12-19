"""The stand's database backup (stand/backup.sh, SRS §18.5), run for real."""

import os
import stat
import time
from pathlib import Path

import pytest
from alembic.config import Config
from alembic.script import ScriptDirectory
from testcontainers.core.container import DockerContainer
from tests.ops.conftest import BACKEND, StandDb, run_backup, start_backup

TABLES = [
    "cameras",
    "zones",
    "incidents",
    "participants",
    "persons",
    "consents",
    "audit_entries",
]


def head() -> str:
    head = ScriptDirectory.from_config(
        Config(BACKEND / "alembic.ini")
    ).get_current_head()
    assert head is not None
    return head


def backups(into: Path) -> list[str]:
    return sorted(p.name for p in into.iterdir())


def counts(path: Path) -> dict[str, str]:
    return dict(line.split(" ", 1) for line in path.read_text().splitlines())


@pytest.fixture
def into(tmp_path: Path) -> Path:
    folder = tmp_path / "backups"
    folder.mkdir(mode=0o700)
    return folder


@pytest.fixture(scope="module", autouse=True)
def three_cameras(stand_db: StandDb) -> None:
    # Values COPY must escape: one line per row all the same.
    stand_db.psql(
        "INSERT INTO cameras (code, name, source_type, source_ref) VALUES"
        " ('cam-1', E'two\\nlines', 'rtsp', 'rtsp://h/1'),"
        " ('cam-2', E'tab\\there', 'rtsp', 'rtsp://h/2'),"
        " ('cam-3', E'back\\\\slash \\\\.', 'rtsp', 'rtsp://h/3')"
    )


def test_a_backup_is_a_complete_dump_with_its_counts(
    stand_db: StandDb, into: Path
) -> None:
    run = run_backup(stand_db, into, "once")

    assert run.code == 0, run
    [counted, dump] = backups(into)
    assert dump.endswith(".dump") and counted == dump.replace(".dump", ".counts")
    assert counts(into / counted) == {
        "revision": head(),
        "cameras": "3",
        **{table: "0" for table in TABLES[1:]},
    }
    # The order the restore drill reads them in.
    assert [line.split()[0] for line in (into / counted).read_text().splitlines()] == [
        "revision",
        *TABLES,
    ]
    assert f"{dump} written" in run.output


def test_a_backup_is_readable_by_its_owner_only(stand_db: StandDb, into: Path) -> None:
    # Face vectors and the audit: personal data.
    run_backup(stand_db, into, "once")

    for name in backups(into):
        mode = stat.S_IMODE((into / name).stat().st_mode)
        assert mode == 0o600, (name, oct(mode))


def test_only_the_newest_backups_are_kept(stand_db: StandDb, into: Path) -> None:
    for old in ("cmd-20200101T000000Z", "cmd-20210101T000000Z"):
        (into / f"{old}.dump").write_text("old")
        (into / f"{old}.counts").write_text("old")
    (into / "notes.txt").write_text("not a backup")
    (into / "cmd-20190101T000000Z.dump.bak").write_text("not one either")

    run = run_backup(stand_db, into, "once", env={"BACKUP_KEEP": "2"})

    assert run.code == 0, run
    names = backups(into)
    assert "cmd-20210101T000000Z.dump" in names
    assert "cmd-20210101T000000Z.counts" in names
    assert not [n for n in names if n.startswith("cmd-20200101")]
    assert "notes.txt" in names and "cmd-20190101T000000Z.dump.bak" in names
    assert len([n for n in names if n.endswith(".dump")]) == 2
    assert "removed old backup cmd-20200101T000000Z.dump" in run.output


def test_a_failed_backup_leaves_nothing_behind(stand_db: StandDb, into: Path) -> None:
    run = run_backup(
        stand_db, into, "once", env={"PGHOST": "192.0.2.1", "PGCONNECT_TIMEOUT": "2"}
    )

    assert run.code != 0
    assert backups(into) == []


@pytest.fixture(scope="module")
def not_migrated(stand_db: StandDb) -> dict[str, str]:
    stand_db.psql("CREATE DATABASE not_migrated")
    return {"PGDATABASE": "not_migrated"}


def test_a_database_that_is_not_migrated_is_no_backup(
    stand_db: StandDb, into: Path, not_migrated: dict[str, str]
) -> None:
    # Fails after the dump was written: that half-made backup goes too.
    run = run_backup(stand_db, into, "once", env=not_migrated)

    assert run.code != 0
    assert "no migration revision in the dump" in run.output
    assert backups(into) == []


def test_a_wrong_login_fails_and_leaves_nothing(stand_db: StandDb, into: Path) -> None:
    run = run_backup(stand_db, into, "once", env={"PGPASSWORD": "wrong"})

    assert run.code != 0
    assert backups(into) == []


def test_a_folder_it_cannot_write_is_named(stand_db: StandDb, into: Path) -> None:
    into.chmod(0o500)
    try:
        run = run_backup(stand_db, into, "once")
    finally:
        into.chmod(0o700)

    assert run.code != 0
    assert "/backups is missing or not writable" in run.output


@pytest.mark.parametrize(
    ("env", "message"),
    [
        ({"BACKUP_EVERY": "10"}, "BACKUP_EVERY must be at least 60"),
        ({"BACKUP_EVERY": "1h"}, "BACKUP_EVERY must be whole seconds"),
        ({"BACKUP_EVERY": "-60"}, "BACKUP_EVERY must be whole seconds"),
        ({"BACKUP_KEEP": "0"}, "BACKUP_KEEP must be at least 1"),
        ({"BACKUP_KEEP": "-1"}, "BACKUP_KEEP must be a whole number"),
        ({"BACKUP_KEEP": "seven"}, "BACKUP_KEEP must be a whole number"),
    ],
)
def test_bad_settings_are_refused(
    stand_db: StandDb, into: Path, env: dict[str, str], message: str
) -> None:
    run = run_backup(stand_db, into, "once", env=env)

    assert run.code != 0
    assert message in run.output
    assert backups(into) == []


def test_an_unknown_command_is_refused(stand_db: StandDb, into: Path) -> None:
    run = run_backup(stand_db, into, "now")

    assert run.code != 0
    assert "usage: backup.sh once|loop" in run.output


def wait_for(container: DockerContainer, text: str, seconds: float = 60) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if text in container.get_wrapped_container().logs().decode():
            return
        time.sleep(0.3)
    raise AssertionError(f"{text!r} not in the logs")


def running(container: DockerContainer) -> bool:
    wrapped = container.get_wrapped_container()
    wrapped.reload()
    return bool(wrapped.status == "running")


def test_the_loop_backs_up_at_once_and_goes_on(stand_db: StandDb, into: Path) -> None:
    container = start_backup(stand_db, into, "loop", env={"BACKUP_EVERY": "60"})
    try:
        wait_for(container, ".dump written")

        assert running(container)
        assert len([n for n in backups(into) if n.endswith(".dump")]) == 1
    finally:
        container.stop()


def test_the_loop_survives_a_failed_backup(stand_db: StandDb, into: Path) -> None:
    # A database restarting must not stop the backups.
    container = start_backup(
        stand_db,
        into,
        "loop",
        env={"BACKUP_EVERY": "60", "PGHOST": "192.0.2.1", "PGCONNECT_TIMEOUT": "2"},
    )
    try:
        wait_for(container, "backup failed; next try in 60s")

        assert running(container)
        assert backups(into) == []
    finally:
        container.stop()


def test_the_loop_survives_a_backup_that_fails_halfway(
    stand_db: StandDb, into: Path, not_migrated: dict[str, str]
) -> None:
    container = start_backup(
        stand_db, into, "loop", env={"BACKUP_EVERY": "60", **not_migrated}
    )
    try:
        wait_for(container, "backup failed; next try in 60s")

        assert running(container)
        assert backups(into) == []
    finally:
        container.stop()


def test_the_script_is_executable() -> None:
    assert os.access(BACKEND / "stand" / "backup.sh", os.X_OK)
