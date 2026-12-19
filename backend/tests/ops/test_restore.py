# ruff: noqa: S608 - the SQL here is fixed test text, never input
"""The restore drill (SRS §18.5, BE-NFR-11), for real: a backup of a stand
database with data is restored into a clean instance as stand/restore.sh
does it, and app.ops.restore_check passes; broken on purpose, it fails."""

import io
import tarfile
import uuid
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession
from testcontainers.community.postgres import PostgresContainer
from tests.conftest import APP_DB_USER
from tests.ops.conftest import (
    BACKEND,
    StandDb,
    run_backup,
    settings_for,
    start_db,
)

from app.config import Settings
from app.db.models import (
    AuditEntry,
    Camera,
    Clip,
    Consent,
    FaceEmbedding,
    Incident,
    Participant,
    Person,
    User,
    Zone,
)
from app.db.session import build_engine, check_app_role_is_limited
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.camera import CameraSourceType
from app.domain.face import EMBEDDING_DIM
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.ops import restore_check
from app.ops.restore_check import (
    COUNTED_TABLES as COUNTED,
)
from app.ops.restore_check import (
    Check,
    Expected,
    read_counts,
    run_checks,
)

ALEMBIC_INI = BACKEND / "alembic.ini"
NOW = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
RESTORE = (BACKEND / "stand" / "restore.sh").read_text()
# The restore steps stand/restore.sh runs in the database container: the
# tests run the same file, so they cannot drift.
RESTORE_DB = BACKEND / "stand" / "restore-db.sh"
# Inside the database container, where its user may write.
IN_CONTAINER = "/var/lib/postgresql"
DUMP_IN_CONTAINER = f"{IN_CONTAINER}/backup.dump"
# Another name than the backed-up instance's owner ("test"): a new host
# need not reuse the old one's login name.
NEW_OWNER = "restored_owner"
UNIT = [1.0] + [0.0] * (EMBEDDING_DIM - 1)


async def fill(settings: Settings) -> None:
    """Rows in every table the drill counts, through the app's login."""
    engine = build_engine(settings)
    async with AsyncSession(engine) as session:
        admin = User(login="admin", password_hash="x", role=Role.ADMINISTRATOR)
        cameras = [
            Camera(
                code=f"cam-{n}",
                # Values a dump must carry through as they are.
                name=f"Camera {n}\nwith 'quotes', a tab\tand \\ backslash",
                source_type=CameraSourceType.RTSP,
                source_ref=f"rtsp://media-server/cam-{n}",
            )
            for n in range(3)
        ]
        session.add_all([admin, *cameras])
        await session.flush()
        session.add(
            Zone(
                camera_id=cameras[0].id,
                name="Door",
                polygon=[[0.1, 0.1], [0.9, 0.1], [0.5, 0.9]],
            )
        )
        incidents = [
            Incident(
                incident_type=IncidentType.FALL,
                severity=Severity.HIGH,
                status=status,
                camera_id=cameras[1].id,
                occurred_at=NOW,
                created_received_at=NOW,
                model_version="fall-1.0",
                measures="Called the medic"
                if status is IncidentStatus.CLOSED
                else None,
            )
            for status in (
                IncidentStatus.NEW,
                IncidentStatus.CONFIRMED,
                IncidentStatus.CLOSED,
            )
        ]
        consent = Consent(
            basis="Written consent",
            granted_at=NOW - timedelta(days=1),
            scope=["identification"],
            expires_at=NOW + timedelta(days=3000),
            confirmation_ref="HR-1",
        )
        session.add_all([*incidents, consent])
        await session.flush()
        person = Person(
            display_label="Ivan P.",
            created_by=admin.id,
            active_consent_id=consent.id,
            search_enabled=True,
        )
        session.add(person)
        await session.flush()
        consent.person_id = person.id
        session.add_all(
            [
                Participant(
                    incident_id=incidents[0].id,
                    run_id="run-1",
                    track_id=track,
                    confidence=0.9,
                    model_version="fall-1.0",
                )
                for track in (1, 2)
            ]
        )
        session.add(
            FaceEmbedding(person_id=person.id, vector=UNIT, model_version="face-1")
        )
        session.add(
            Clip(
                incident_id=incidents[1].id,
                start_at=NOW,
                end_at=NOW + timedelta(seconds=10),
            )
        )
        session.add_all(
            [
                AuditEntry(
                    actor_id=admin.id,
                    actor_role=Role.ADMINISTRATOR,
                    action="camera.create",
                    object_type=AuditObjectType.CAMERA,
                    object_id=str(camera.id),
                    result=AuditResult.SUCCESS,
                    access_context={"request_id": f"r-{n}"},
                )
                for n, camera in enumerate(cameras)
            ]
        )
        await session.commit()
    await engine.dispose()


def copy_into(container: PostgresContainer, data: bytes, path: str) -> None:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w") as tar:
        info = tarfile.TarInfo(Path(path).name)
        info.size = len(data)
        info.mode = 0o644
        tar.addfile(info, io.BytesIO(data))
    container.get_wrapped_container().put_archive(
        str(Path(path).parent), packed.getvalue()
    )


def restore(
    container: PostgresContainer, dump: Path, database: str | None = None
) -> tuple[int, str]:
    """stand/restore-db.sh, as stand/restore.sh runs it."""
    copy_into(container, dump.read_bytes(), DUMP_IN_CONTAINER)
    copy_into(container, RESTORE_DB.read_bytes(), f"{IN_CONTAINER}/restore-db.sh")
    code, output = container.get_wrapped_container().exec_run(
        ["sh", f"{IN_CONTAINER}/restore-db.sh", DUMP_IN_CONTAINER],
        environment={
            "POSTGRES_USER": container.username,
            "POSTGRES_DB": database or container.dbname,
        },
    )
    return int(code), output.decode()


def psql(container: PostgresContainer, sql: str, database: str | None = None) -> str:
    code, output = container.get_wrapped_container().exec_run(
        [
            "psql",
            "-v",
            "ON_ERROR_STOP=1",
            "-At",
            "-U",
            container.username,
            "-d",
            database or container.dbname,
            "-c",
            sql,
        ]
    )
    assert code == 0, output.decode()
    return str(output.decode()).strip()


@pytest.fixture(scope="module")
def backup(
    stand_db: StandDb, tmp_path_factory: pytest.TempPathFactory
) -> tuple[Path, Expected]:
    import asyncio

    asyncio.run(fill(stand_db.settings))
    into = tmp_path_factory.mktemp("backups")
    into.chmod(0o700)
    run = run_backup(stand_db, into, "once")
    assert run.code == 0, run.output
    [dump] = into.glob("*.dump")
    with dump.with_suffix(".counts").open() as counts:
        return dump, read_counts(counts)


@pytest.fixture(scope="module")
def clean() -> Iterator[PostgresContainer]:
    """A clean instance: the app's login made by its first start, nothing
    else (no migrations)."""
    container = start_db(owner=NEW_OWNER)
    try:
        yield container
    finally:
        container.stop()


@pytest.fixture(scope="module")
def restored(
    clean: PostgresContainer, backup: tuple[Path, Expected]
) -> Iterator[Settings]:
    code, output = restore(clean, backup[0])
    assert code == 0, output
    yield from settings_for(clean)


def by_name(checks: list[Check]) -> dict[str, Check]:
    return {check.name: check for check in checks}


async def test_the_backup_counted_every_table(backup: tuple[Path, Expected]) -> None:
    assert backup[1].counts == {
        "cameras": 3,
        "zones": 1,
        "incidents": 3,
        "participants": 2,
        "persons": 1,
        "consents": 1,
        "audit_entries": 3,
    }


async def test_a_restored_backup_passes_the_drill(
    restored: Settings, backup: tuple[Path, Expected]
) -> None:
    checks = await run_checks(restored, backup[1], ALEMBIC_INI)

    assert [c.line() for c in checks if not c.ok] == []
    names = by_name(checks)
    assert names["count audit_entries"].detail == "3, the backup's 3"
    assert names["migrations"].detail.startswith("at this code's head")
    assert {c.name for c in checks} >= {
        "revision",
        "I1 constraints checked",
        "I3 searchable persons have a valid consent (expiry: the sweep)",
        "I4 face vectors only for searchable persons",
        "I5 every vector has its model version",
        "I6 clips only for incidents, not suspicions",
        "I7 no closed incident without measures",
        "I8 the app cannot change or delete the audit",
        "I9 track IDs unique within an incident and run",
        "default rights: later tables reach the app",
    }
    assert names["default rights: later tables reach the app"].detail == "as granted"


async def test_the_data_comes_back_as_it_was(restored: Settings) -> None:
    engine = build_engine(restored)
    async with AsyncSession(engine) as session:
        names = (await session.scalars(select(Camera.name).order_by(Camera.code))).all()
        vector = await session.scalar(select(FaceEmbedding.vector))
    await engine.dispose()

    assert names[0] == "Camera 0\nwith 'quotes', a tab\tand \\ backslash"
    assert vector is not None and list(vector) == UNIT


async def test_the_app_works_on_the_restored_database_with_its_rights(
    restored: Settings,
) -> None:
    # The app's login is made by the clean instance, not restored; the grants
    # in the dump reach it through its group role.
    engine = build_engine(restored)
    try:
        await check_app_role_is_limited(engine)
        async with AsyncSession(engine) as session:
            session.add(
                AuditEntry(
                    actor_id=None,
                    actor_role=None,
                    action="restore.probe",
                    object_type=AuditObjectType.CAMERA,
                    object_id="x",
                    result=AuditResult.SUCCESS,
                    access_context={},
                )
            )
            await session.flush()
            with pytest.raises(DBAPIError, match="permission denied"):
                await session.execute(text("UPDATE audit_entries SET action = 'x'"))
            await session.rollback()
    finally:
        await engine.dispose()


def test_restoring_over_data_stops_at_the_first_error_and_keeps_it(
    stand_db: StandDb, backup: tuple[Path, Expected]
) -> None:
    # One transaction: nothing of a failed restore stays.
    before = stand_db.psql("SELECT count(*) FROM cameras")

    code, output = restore(stand_db.container, backup[0])

    assert code != 0
    assert "already exists" in output
    assert stand_db.psql("SELECT count(*) FROM cameras") == before


def test_restore_sh_runs_the_tested_restore_steps() -> None:
    assert 'cp stand/restore-db.sh "database:$inside/restore-db.sh"' in RESTORE
    assert 'sh "$inside/restore-db.sh" "$inside/backup.dump"' in RESTORE


def test_all_is_restored_in_one_transaction_as_this_instances_owner() -> None:
    steps = RESTORE_DB.read_text()
    assert 'pg_restore --no-owner --use-list="$work/rest.list"' in steps
    assert (
        "psql -X -q -v ON_ERROR_STOP=1 --single-transaction --output=/dev/null \\\n"
        '    -U "$POSTGRES_USER" -d "$POSTGRES_DB" -f "$work/restore.sql"'
    ) in steps


def test_tables_made_after_the_restore_reach_the_app(
    restored: Settings, clean: PostgresContainer
) -> None:
    # The old owner's default privileges (migration dc79901129d9), now for
    # this owner of another name: a later migration's table reaches the app.
    psql(clean, "CREATE TABLE made_later (id int); CREATE SEQUENCE made_later_seq")
    try:
        rights = psql(
            clean,
            "SELECT has_table_privilege('app_runtime', 'made_later', "
            "'SELECT, INSERT, UPDATE, DELETE'), "
            "has_sequence_privilege('app_runtime', 'made_later_seq', 'USAGE')",
        )
    finally:
        psql(clean, "DROP TABLE made_later; DROP SEQUENCE made_later_seq")
    assert rights == "t|t"
    assert clean.username != "test"


def test_default_privileges_of_several_roles_are_refused(
    clean: PostgresContainer,
) -> None:
    # Not a dump of the stand: its defaults cannot all become this owner's.
    old, new = "two_defaults", "two_defaults_restored"
    psql(clean, f"CREATE DATABASE {old}")
    psql(clean, f"CREATE DATABASE {new}")
    psql(clean, "CREATE ROLE other_owner")
    try:
        psql(
            clean,
            "ALTER DEFAULT PRIVILEGES FOR ROLE other_owner IN SCHEMA public "
            "GRANT SELECT ON TABLES TO app_runtime; "
            "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
            "GRANT SELECT ON TABLES TO app_runtime",
            old,
        )
        dumped = f"{IN_CONTAINER}/two.dump"
        code, output = clean.get_wrapped_container().exec_run(
            ["pg_dump", "-Fc", "-U", clean.username, "-d", old, "-f", dumped]
        )
        assert code == 0, output.decode()
        copy_into(clean, RESTORE_DB.read_bytes(), f"{IN_CONTAINER}/restore-db.sh")
        code, output = clean.get_wrapped_container().exec_run(
            ["sh", f"{IN_CONTAINER}/restore-db.sh", dumped],
            environment={"POSTGRES_USER": clean.username, "POSTGRES_DB": new},
        )

        assert code != 0
        assert "default privileges of 2 roles in the dump" in output.decode()
        assert psql(clean, "SELECT count(*) FROM pg_default_acl", new) == "0"
    finally:
        psql(clean, f"DROP DATABASE {old}")
        psql(clean, f"DROP DATABASE {new}")
        psql(clean, "DROP ROLE other_owner")


# Broken on purpose: each in its own copy of the restored database.

PERSON = "(SELECT id FROM persons LIMIT 1)"


def drop_constraint(table: str, like: str) -> str:
    return (
        "DO $$ DECLARE c text; BEGIN "
        "SELECT conname INTO STRICT c FROM pg_constraint "
        f"WHERE conrelid = '{table}'::regclass "
        f"AND pg_get_constraintdef(oid) LIKE '{like}'; "
        f"EXECUTE format('ALTER TABLE {table} DROP CONSTRAINT %I', c); END $$;"
    )


BREAKAGES = [
    (
        "count cameras",
        "INSERT INTO cameras (code, name, source_type, source_ref) "
        "VALUES ('x', 'x', 'rtsp', 'rtsp://h/x')",
    ),
    ("revision", "UPDATE alembic_version SET version_num = '0000dead0000'"),
    (
        "I1 constraints checked",
        "ALTER TABLE cameras ADD CONSTRAINT probe CHECK (code <> 'cam-1') NOT VALID",
    ),
    (
        "I3 searchable persons have a valid consent (expiry: the sweep)",
        f"UPDATE persons SET active_consent_id = gen_random_uuid() WHERE id = {PERSON}",
    ),
    (
        "I3 searchable persons have a valid consent (expiry: the sweep)",
        "UPDATE consents SET status = 'revoked', revoked_at = now()",
    ),
    (
        "I4 face vectors only for searchable persons",
        "UPDATE persons SET search_enabled = false, active_consent_id = NULL",
    ),
    (
        "I5 every vector has its model version",
        drop_constraint("face_embeddings", "%btrim((model_version)%")
        + " UPDATE face_embeddings SET model_version = ' '",
    ),
    (
        "I6 clips only for incidents, not suspicions",
        "UPDATE incidents SET status = 'NOT_CONFIRMED' "
        "WHERE id = (SELECT incident_id FROM clips)",
    ),
    (
        "I7 no closed incident without measures",
        drop_constraint("incidents", "%measures%")
        + " UPDATE incidents SET measures = '  ' WHERE status = 'CLOSED'",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "GRANT UPDATE ON audit_entries TO app_runtime",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "REVOKE INSERT ON audit_entries FROM app_runtime",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "GRANT UPDATE (reason) ON audit_entries TO app_runtime",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "GRANT DELETE ON audit_entries TO app_runtime",
    ),
    (
        # Straight to the app's login, past its group role.
        "I8 the app cannot change or delete the audit",
        f"GRANT UPDATE ON audit_entries TO {APP_DB_USER}",
    ),
    (
        "I3 searchable persons have a valid consent (expiry: the sweep)",
        "UPDATE consents SET scope = ARRAY['other']",
    ),
    (
        "I6 clips only for incidents, not suspicions",
        "UPDATE incidents SET status = 'SUSPECTED' "
        "WHERE id = (SELECT incident_id FROM clips)",
    ),
    (
        "I7 no closed incident without measures",
        drop_constraint("incidents", "%measures%")
        + " UPDATE incidents SET measures = NULL WHERE status = 'CLOSED'",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "GRANT TRUNCATE ON audit_entries TO app_runtime",
    ),
    (
        "I8 the app cannot change or delete the audit",
        "REVOKE SELECT ON audit_entries FROM app_runtime",
    ),
    (
        "I9 track IDs unique within an incident and run",
        drop_constraint("participants", "UNIQUE (incident_id, run_id, track_id)")
        + " UPDATE participants SET track_id = 1",
    ),
    (
        "default rights: later tables reach the app",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        "REVOKE DELETE ON TABLES FROM app_runtime",
    ),
    (
        "default rights: later tables reach the app",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        "REVOKE USAGE ON SEQUENCES FROM app_runtime",
    ),
    (
        "default rights: later tables reach the app",
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        "GRANT TRUNCATE ON TABLES TO app_runtime",
    ),
]


@pytest.fixture
async def broken_copy(
    clean: PostgresContainer, restored: Settings
) -> AsyncIterator[tuple[str, Settings]]:
    name = f"broken_{uuid.uuid4().hex[:8]}"
    psql(clean, f"CREATE DATABASE {name} TEMPLATE {clean.dbname}", database="postgres")
    for settings in settings_for(clean):
        yield name, settings.model_copy(update={"db_name": name})
    psql(clean, f"DROP DATABASE {name}", database="postgres")


@pytest.mark.parametrize(("rule", "sql"), BREAKAGES)
async def test_a_broken_restore_fails_the_drill(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
    rule: str,
    sql: str,
) -> None:
    name, settings = broken_copy
    psql(clean, sql, database=name)

    checks = by_name(await run_checks(settings, backup[1], ALEMBIC_INI))

    assert checks[rule].ok is False, checks[rule].line()
    # Only what the breakage touches fails (the revision's also fails
    # "migrations": an unknown revision).
    others = {n for n, c in checks.items() if not c.ok} - {rule, "migrations"}
    assert others == set(), others


async def test_an_older_revision_passes_and_says_the_start_migrates_it(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
) -> None:
    name, settings = broken_copy
    known, head = restore_check.known_revisions(ALEMBIC_INI)
    older = next(r for r in sorted(known) if r != head)
    psql(clean, f"UPDATE alembic_version SET version_num = '{older}'", database=name)
    expected = Expected(older, backup[1].counts)

    checks = by_name(await run_checks(settings, expected, ALEMBIC_INI))

    assert checks["migrations"].ok
    assert checks["migrations"].detail == f"{older}; the start migrates it to {head}"


def test_the_check_runs_as_a_command(
    restored: Settings,
    backup: tuple[Path, Expected],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counts = backup[0].with_suffix(".counts").read_text()
    monkeypatch.setattr("sys.stdin", io.StringIO(counts))
    monkeypatch.setattr(restore_check, "get_settings", lambda: restored)

    code = restore_check.main(["--alembic-ini", str(ALEMBIC_INI)])

    out = capsys.readouterr().out
    assert code == 0, out
    assert out.splitlines()[-1].endswith(" ok, 0 failed")
    assert "ok   count cameras: 3, the backup's 3" in out


@pytest.mark.parametrize(
    "counts",
    [
        "",
        "revision abc\n",
        "revision abc\ncameras 1\n",
        "revision abc\n" + "".join(f"{t} 1\n" for t in COUNTED) + "users 1\n",
        "revision abc\n" + "".join(f"{t} 1\n" for t in COUNTED) + "cameras 2\n",
        "revision abc\nrevision def\n" + "".join(f"{t} 1\n" for t in COUNTED),
        "revision abc\n" + "".join(f"{t} x\n" for t in COUNTED),
        "revision abc\n" + "".join(f"{t} -1\n" for t in COUNTED),
        "revision \n" + "".join(f"{t} 1\n" for t in COUNTED),
        # A digit to str.isdigit(), not to int().
        "revision abc\n" + "".join(f"{t} \u00b2\n" for t in COUNTED),
    ],
)
def test_anything_but_a_counts_file_is_refused(
    counts: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Only fixed table names ever reach SQL; a stray line is no backup.
    monkeypatch.setattr("sys.stdin", io.StringIO(counts))

    assert restore_check.main([]) == 2
    assert capsys.readouterr().err.startswith("not a counts file: ")


def test_a_counts_file_is_read() -> None:
    text = "revision abc\n" + "".join(f"{t} {n}\n" for n, t in enumerate(COUNTED))

    expected = read_counts(io.StringIO(text))

    assert expected == Expected("abc", {t: n for n, t in enumerate(COUNTED)})


def test_many_records_are_shown_by_count_and_the_first_few() -> None:
    found = [f"id-{n}" for n in range(8)]

    assert restore_check._ids(found) == (
        "8 found: id-0, id-1, id-2, id-3, id-4 and 3 more"
    )
    assert restore_check._ids(found[:2]) == "2 found: id-0, id-1"


def test_a_failed_check_fails_the_command(
    restored: Settings,
    backup: tuple[Path, Expected],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    counts = backup[0].with_suffix(".counts").read_text()
    wrong = counts.replace("cameras 3", "cameras 4")
    monkeypatch.setattr("sys.stdin", io.StringIO(wrong))
    monkeypatch.setattr(restore_check, "get_settings", lambda: restored)

    code = restore_check.main(["--alembic-ini", str(ALEMBIC_INI)])

    out = capsys.readouterr().out
    assert code == 1
    assert "FAIL count cameras: 3, the backup's 4" in out
    assert out.splitlines()[-1].endswith(" ok, 1 failed")


async def test_a_backup_from_newer_code_fails_the_drill(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
) -> None:
    # Its revision matches its own counts file, but this code cannot run it.
    name, settings = broken_copy
    psql(
        clean, "UPDATE alembic_version SET version_num = 'ffff0000newer'", database=name
    )
    expected = Expected("ffff0000newer", backup[1].counts)

    checks = by_name(await run_checks(settings, expected, ALEMBIC_INI))

    assert checks["revision"].ok
    assert checks["migrations"].ok is False
    assert checks["migrations"].detail == "ffff0000newer is not a revision of this code"


async def test_a_consent_expired_since_the_backup_is_left_to_the_sweep(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
) -> None:
    # Still "valid" in the backup, past its end now: the first consent sweep
    # after the start ends it (I3 reads the status, not the clock).
    name, settings = broken_copy
    psql(clean, "UPDATE consents SET expires_at = now() - interval '1 day'", name)

    checks = by_name(await run_checks(settings, backup[1], ALEMBIC_INI))

    assert checks["I3 searchable persons have a valid consent (expiry: the sweep)"].ok


async def test_wrong_default_rights_are_named(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
) -> None:
    name, settings = broken_copy
    psql(
        clean,
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        "REVOKE DELETE ON TABLES FROM app_runtime; "
        "ALTER DEFAULT PRIVILEGES IN SCHEMA public "
        "GRANT UPDATE ON SEQUENCES TO app_runtime",
        name,
    )

    checks = by_name(await run_checks(settings, backup[1], ALEMBIC_INI))

    assert checks["default rights: later tables reach the app"].detail == (
        "app_runtime has UPDATE on new sequences; lacks DELETE on new tables"
    )


async def test_default_rights_of_other_roles_do_not_count(
    clean: PostgresContainer,
    broken_copy: tuple[str, Settings],
    backup: tuple[Path, Expected],
) -> None:
    # Only what this owner's later tables give the app: another role's
    # defaults neither stand in for them nor break them.
    name, settings = broken_copy
    psql(clean, "CREATE ROLE someone_else")
    grant = "IN SCHEMA public {} TRUNCATE ON TABLES {} app_runtime"
    try:
        psql(
            clean,
            "ALTER DEFAULT PRIVILEGES FOR ROLE someone_else "
            + grant.format("GRANT", "TO"),
            name,
        )

        checks = by_name(await run_checks(settings, backup[1], ALEMBIC_INI))

        assert checks["default rights: later tables reach the app"].ok
    finally:
        psql(
            clean,
            "ALTER DEFAULT PRIVILEGES FOR ROLE someone_else "
            + grant.format("REVOKE", "FROM"),
            name,
        )
        psql(clean, "DROP ROLE someone_else")
