"""The restore drill's check (SRS §18.5, BE-NFR-11).

After a backup was restored into a clean database (stand/restore.sh):

- the migration revision is the backup's, and one this code knows;
- the row counts of cameras, zones, incidents, participants, persons,
  consents and audit entries match the backup's counts file
  (stand/backup.sh writes it next to the dump);
- the integrity rules of §12.5 hold: no constraint came back unchecked
  (I1), searchable persons have a valid consent (I3), face vectors only for
  them (I4), every vector has its model version (I5), clips only for
  incidents that are not suspicions (I6), no closed incident without
  measures (I7), the app login still cannot change or delete the audit
  (I8), track IDs unique within an incident and run (I9);
- tables and sequences a later migration makes still reach the app: the
  schema owner's default privileges came back, for this host's owner.

    python -m app.ops.restore_check < backups/cmd-<time>.counts

Connects as the schema owner (DB_MIGRATION_*), as migrations do. Prints one
line per check, with counts and record IDs only; exits 1 if any failed.
I2 and I10 are rules of one transaction, which a restore cannot break and a
check afterwards cannot see.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, create_async_engine

from app.config import Settings, get_settings
from app.domain.face import IDENTIFICATION_SCOPE, ConsentStatus
from app.domain.incident import IncidentStatus

# What the drill compares (§18.5), in the counts file's order. Fixed names:
# only these ever reach SQL.
COUNTED_TABLES = (
    "cameras",
    "zones",
    "incidents",
    "participants",
    "persons",
    "consents",
    "audit_entries",
)
# Shown at most per failed rule; the count says how many in all.
SHOWN_IDS = 5
# The group role that holds the app's rights (migrations grant it).
APP_ROLE = "app_runtime"


class CountsFileError(ValueError):
    """The counts file is not one stand/backup.sh wrote."""


@dataclass(frozen=True)
class Expected:
    revision: str
    counts: dict[str, int]


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str

    def line(self) -> str:
        return f"{'ok  ' if self.ok else 'FAIL'} {self.name}: {self.detail}"


def _whole(value: str) -> bool:
    # ASCII only: "²".isdigit() holds, but int() refuses it.
    return value.isascii() and value.isdigit()


def read_counts(source: TextIO) -> Expected:
    """The backup's revision and counts; anything else is refused."""
    revision: str | None = None
    counts: dict[str, int] = {}
    for number, line in enumerate(source.read().splitlines(), start=1):
        key, _, value = line.partition(" ")
        if key == "revision" and revision is None and value:
            revision = value
        elif key in COUNTED_TABLES and key not in counts and _whole(value):
            counts[key] = int(value)
        else:
            raise CountsFileError(f"line {number} is not a backup count")
    if revision is None or set(counts) != set(COUNTED_TABLES):
        raise CountsFileError("the revision or a table's count is missing")
    return Expected(revision, counts)


def known_revisions(alembic_ini: Path) -> tuple[set[str], str | None]:
    """Every revision this code has, and its head."""
    script = ScriptDirectory.from_config(Config(alembic_ini))
    return {r.revision for r in script.walk_revisions()}, script.get_current_head()


# Each rule: the IDs of the records that break it, from fixed SQL.
RULES: tuple[tuple[str, str], ...] = (
    (
        "I1 constraints checked",
        "SELECT conrelid::regclass::text || '.' || conname FROM pg_constraint "
        "WHERE NOT convalidated AND connamespace = 'public'::regnamespace "
        "ORDER BY 1",
    ),
    (
        # Expiry is left to the consent sweep: a backup taken before a consent
        # expired is restored as it was, and the first sweep ends it.
        "I3 searchable persons have a valid consent (expiry: the sweep)",
        "SELECT p.id::text FROM persons p LEFT JOIN consents c "
        "ON c.id = p.active_consent_id AND c.person_id = p.id "
        "AND c.status = :valid AND :scope = ANY(c.scope) "
        "WHERE p.search_enabled AND c.id IS NULL ORDER BY 1",
    ),
    (
        "I4 face vectors only for searchable persons",
        "SELECT DISTINCT e.person_id::text FROM face_embeddings e "
        "JOIN persons p ON p.id = e.person_id WHERE NOT p.search_enabled "
        "ORDER BY 1",
    ),
    (
        "I5 every vector has its model version",
        "SELECT id::text FROM face_embeddings "
        "WHERE coalesce(btrim(model_version), '') = '' "
        "UNION SELECT id::text FROM participant_embeddings "
        "WHERE coalesce(btrim(embedding_model_version), '') = '' ORDER BY 1",
    ),
    (
        "I6 clips only for incidents, not suspicions",
        "SELECT c.id::text FROM clips c JOIN incidents i ON i.id = c.incident_id "
        "WHERE i.status IN (:suspected, :not_confirmed) ORDER BY 1",
    ),
    (
        "I7 no closed incident without measures",
        "SELECT id::text FROM incidents WHERE status = :closed "
        "AND (measures IS NULL OR measures !~ '\\S') ORDER BY 1",
    ),
    (
        "I9 track IDs unique within an incident and run",
        "SELECT incident_id::text FROM participants "
        "GROUP BY incident_id, run_id, track_id HAVING count(*) > 1 ORDER BY 1",
    ),
)

RULE_PARAMS = {
    "valid": ConsentStatus.VALID.value,
    "scope": IDENTIFICATION_SCOPE,
    "suspected": IncidentStatus.SUSPECTED.value,
    "not_confirmed": IncidentStatus.NOT_CONFIRMED.value,
    "closed": IncidentStatus.CLOSED.value,
}


def _ids(found: Sequence[str]) -> str:
    shown = ", ".join(found[:SHOWN_IDS])
    more = f" and {len(found) - SHOWN_IDS} more" if len(found) > SHOWN_IDS else ""
    return f"{len(found)} found: {shown}{more}"


async def _revision_checks(
    connection: AsyncConnection, expected: Expected, alembic_ini: Path
) -> list[Check]:
    restored = await connection.scalar(text("SELECT version_num FROM alembic_version"))
    known, head = known_revisions(alembic_ini)
    checks = [
        Check(
            "revision",
            restored == expected.revision,
            f"{restored}, the backup's {expected.revision}",
        )
    ]
    if restored not in known:
        checks.append(
            Check("migrations", False, f"{restored} is not a revision of this code")
        )
    elif restored == head:
        checks.append(Check("migrations", True, f"at this code's head {head}"))
    else:
        # Not a failure: starting the stand migrates it ("migrate" service).
        checks.append(
            Check("migrations", True, f"{restored}; the start migrates it to {head}")
        )
    return checks


async def _count_checks(connection: AsyncConnection, expected: Expected) -> list[Check]:
    checks = []
    for table in COUNTED_TABLES:
        # The name is one of COUNTED_TABLES, never input.
        found = await connection.scalar(text(f"SELECT count(*) FROM {table}"))  # noqa: S608
        want = expected.counts[table]
        checks.append(
            Check(f"count {table}", found == want, f"{found}, the backup's {want}")
        )
    return checks


_ANY_COLUMN = "SELECT has_any_column_privilege(:role, 'audit_entries', :right)"
_TABLE = "SELECT has_table_privilege(:role, 'audit_entries', :right)"


async def _audit_rights_check(connection: AsyncConnection, app_user: str) -> Check:
    # I8: the grants came back as they were. The app login (created on the
    # clean instance, not restored) and its group role.
    # SELECT, INSERT and UPDATE can be granted per column (INSERT is: the
    # app never sets the ID or the time), so any column counts; one column
    # it may update would already break the rule.
    wrong = []
    for role in (APP_ROLE, app_user):
        for right, allowed, query in (
            ("SELECT", True, _ANY_COLUMN),
            ("INSERT", True, _ANY_COLUMN),
            ("UPDATE", False, _ANY_COLUMN),
            ("DELETE", False, _TABLE),
            ("TRUNCATE", False, _TABLE),
        ):
            has = await connection.scalar(text(query), {"role": role, "right": right})
            if bool(has) is not allowed:
                wrong.append(f"{role} {'lacks' if allowed else 'has'} {right}")
    return Check(
        "I8 the app cannot change or delete the audit",
        not wrong,
        "as granted" if not wrong else "; ".join(wrong),
    )


# Migration dc79901129d9: what the owner's later tables and sequences give
# the app's role ("r" tables, "S" sequences).
DEFAULT_RIGHTS = frozenset(
    {
        ("r", "SELECT"),
        ("r", "INSERT"),
        ("r", "UPDATE"),
        ("r", "DELETE"),
        ("S", "USAGE"),
        ("S", "SELECT"),
    }
)
_DEFAULTS = (
    "SELECT d.defaclobjtype::text, a.privilege_type FROM pg_default_acl d "
    "CROSS JOIN LATERAL aclexplode(d.defaclacl) a "
    "WHERE d.defaclrole = current_user::text::regrole "
    "AND d.defaclnamespace = 'public'::regnamespace "
    "AND a.grantee = CAST(:role AS regrole)"
)
_KINDS = {"r": "tables", "S": "sequences"}


async def _default_rights_check(connection: AsyncConnection) -> Check:
    found = {
        (kind, right)
        for kind, right in (
            await connection.execute(text(_DEFAULTS), {"role": APP_ROLE})
        )
    }
    wrong = [
        f"{'lacks' if (kind, right) in DEFAULT_RIGHTS else 'has'} {right} on new "
        f"{_KINDS.get(kind, kind)}"
        for kind, right in sorted(DEFAULT_RIGHTS ^ found)
    ]
    return Check(
        "default rights: later tables reach the app",
        not wrong,
        "as granted" if not wrong else f"{APP_ROLE} " + "; ".join(wrong),
    )


async def run_checks(
    settings: Settings, expected: Expected, alembic_ini: Path
) -> list[Check]:
    engine = create_async_engine(settings.migration_database_url)
    try:
        async with engine.connect() as connection:
            checks = await _revision_checks(connection, expected, alembic_ini)
            checks += await _count_checks(connection, expected)
            for name, sql in RULES:
                found = [
                    str(row)
                    for row in (await connection.scalars(text(sql), RULE_PARAMS)).all()
                ]
                checks.append(
                    Check(name, not found, "none" if not found else _ids(found))
                )
            checks.append(await _audit_rights_check(connection, settings.db_user))
            checks.append(await _default_rights_check(connection))
    finally:
        await engine.dispose()
    return checks


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ops.restore_check",
        description="Check a restored database against its backup's counts "
        "file (read from stdin).",
    )
    parser.add_argument(
        "--alembic-ini",
        type=Path,
        default=Path("alembic.ini"),
        help="where this code's migrations are configured (default: %(default)s)",
    )
    args = parser.parse_args(argv)
    try:
        expected = read_counts(sys.stdin)
    except CountsFileError as error:
        print(f"not a counts file: {error}", file=sys.stderr)
        return 2
    checks = asyncio.run(run_checks(get_settings(), expected, args.alembic_ini))
    for check in checks:
        print(check.line())
    failed = [check for check in checks if not check.ok]
    print(f"restore check: {len(checks) - len(failed)} ok, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
