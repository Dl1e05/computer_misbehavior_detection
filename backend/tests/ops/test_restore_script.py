"""stand/restore.sh refuses what it cannot restore before it touches the
stand. (The restore itself: test_restore.py; the whole drill on a stand:
README, "Резервные копии".)"""

import os
import subprocess
from pathlib import Path

import pytest
from tests.ops.conftest import BACKEND

SCRIPT = BACKEND / "stand" / "restore.sh"


@pytest.fixture
def fake_docker(tmp_path: Path) -> Path:
    """A docker that only says it was called: the guards come before it."""
    folder = tmp_path / "bin"
    folder.mkdir()
    docker = folder / "docker"
    docker.write_text('#!/bin/sh\necho "fake docker $*" >&2\nexit 97\n')
    docker.chmod(0o755)
    return folder


def restore(
    fake_docker: Path, *args: str, cwd: Path = BACKEND
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603 - our own script, test arguments
        ["/bin/sh", str(SCRIPT), *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        env={"PATH": f"{fake_docker}:/usr/bin:/bin"},
        timeout=30,
        check=False,
    )


@pytest.fixture
def pair(tmp_path: Path) -> Path:
    dump = tmp_path / "cmd-20261219T000000Z.dump"
    dump.write_bytes(b"dump")
    dump.with_suffix(".counts").write_text("revision x\n")
    return dump


@pytest.mark.parametrize("args", [(), ("a.dump", "b.dump")])
def test_one_backup_is_named(fake_docker: Path, args: tuple[str, ...]) -> None:
    result = restore(fake_docker, *args)

    assert result.returncode == 1
    assert "usage: stand/restore.sh backups/cmd-<time>.dump" in result.stderr


def test_only_a_dump_is_taken(fake_docker: Path, pair: Path) -> None:
    result = restore(fake_docker, str(pair.with_suffix(".counts")))

    assert result.returncode == 1
    assert "is not a .dump file of stand/backup.sh" in result.stderr


def test_a_missing_dump_is_named(fake_docker: Path, tmp_path: Path) -> None:
    result = restore(fake_docker, str(tmp_path / "cmd-x.dump"))

    assert result.returncode == 1
    assert "cannot read" in result.stderr


def test_a_dump_without_its_counts_is_refused(fake_docker: Path, pair: Path) -> None:
    pair.with_suffix(".counts").unlink()

    result = restore(fake_docker, str(pair))

    assert result.returncode == 1
    assert "(written next to each dump)" in result.stderr


def test_it_runs_from_backend_only(fake_docker: Path, pair: Path) -> None:
    result = restore(fake_docker, str(pair), cwd=pair.parent)

    assert result.returncode == 1
    assert "run it from backend/, where compose.yaml is" in result.stderr


def test_a_good_pair_gets_past_the_guards(fake_docker: Path, pair: Path) -> None:
    result = restore(fake_docker, str(pair))

    # First it asks what runs; that failing stops it there.
    assert result.stderr == "fake docker compose ps --status running --services\n"
    assert result.returncode == 97


def test_the_script_is_executable() -> None:
    assert os.access(SCRIPT, os.X_OK)


@pytest.fixture
def stand_docker(tmp_path: Path) -> Path:
    """A docker that plays the stand: FAKE_RUNNING for "compose ps",
    FAKE_TABLES for the table count; every call goes to calls.log."""
    folder = tmp_path / "stand-bin"
    folder.mkdir()
    docker = folder / "docker"
    docker.write_text(
        "#!/bin/sh\n"
        'echo "$*" >>"$FAKE_LOG"\n'
        'case "$*" in\n'
        '"compose ps"*) printf "%s" "$FAKE_RUNNING" ;;\n'
        '*"exec -T database sh -c psql"*) echo "$FAKE_TABLES" ;;\n'
        '*"sh /tmp/cmd-restore/restore-db.sh"*) exit "${FAKE_RESTORE:-0}" ;;\n'
        '"compose run"*) echo "restore check: 17 ok, 0 failed" ;;\n'
        "esac\n"
    )
    docker.chmod(0o755)
    return folder


def play(
    stand_docker: Path, pair: Path, running: str, tables: str, restore: str = "0"
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    log = stand_docker / "calls.log"
    result = subprocess.run(  # noqa: S603 - our own script, test arguments
        ["/bin/sh", str(SCRIPT), str(pair)],
        cwd=BACKEND,
        capture_output=True,
        text=True,
        env={
            "PATH": f"{stand_docker}:/usr/bin:/bin",
            "FAKE_LOG": str(log),
            "FAKE_RUNNING": running,
            "FAKE_TABLES": tables,
            "FAKE_RESTORE": restore,
        },
        timeout=30,
        check=False,
    )
    return result, log.read_text().splitlines() if log.exists() else []


def test_a_running_stand_is_not_restored_over(stand_docker: Path, pair: Path) -> None:
    result, calls = play(stand_docker, pair, "database\napi\nevents-worker\n", "0")

    assert result.returncode == 1
    assert (
        "stop the stand first (docker compose stop); running: api events-worker"
        in result.stderr
    )
    assert calls == ["compose ps --status running --services"]


def test_a_database_with_tables_is_not_restored_over(
    stand_docker: Path, pair: Path
) -> None:
    result, calls = play(stand_docker, pair, "database\n", "25")

    assert result.returncode == 1
    assert "the database is not empty (25 tables)" in result.stderr
    assert not [c for c in calls if "restore-db.sh" in c]


def test_a_clean_database_is_restored_then_checked(
    stand_docker: Path, pair: Path
) -> None:
    result, calls = play(stand_docker, pair, "", "0")

    assert result.returncode == 0, result.stderr
    assert calls[1] == "compose up -d --wait database"
    assert calls[3:] == [
        'compose exec -T database sh -c rm -rf "$1" && mkdir -m 700 "$1" '
        "sh /tmp/cmd-restore",
        f"compose cp {pair} database:/tmp/cmd-restore/backup.dump",
        "compose cp stand/restore-db.sh database:/tmp/cmd-restore/restore-db.sh",
        "compose exec -T database sh /tmp/cmd-restore/restore-db.sh "
        "/tmp/cmd-restore/backup.dump",
        "compose run --rm --no-deps -T migrate python -m app.ops.restore_check",
        "compose exec -T database rm -rf /tmp/cmd-restore",
    ]
    assert "start the stand: docker compose up -d --wait" in result.stdout


def test_a_failed_restore_is_not_checked_and_its_copy_removed(
    stand_docker: Path, pair: Path
) -> None:
    # The dump holds personal data: it does not stay in the container.
    result, calls = play(stand_docker, pair, "", "0", restore="1")

    assert result.returncode == 1
    assert not [c for c in calls if "restore_check" in c]
    assert calls[-1] == "compose exec -T database rm -rf /tmp/cmd-restore"


def test_the_restore_steps_are_executable() -> None:
    assert os.access(BACKEND / "stand" / "restore-db.sh", os.X_OK)
