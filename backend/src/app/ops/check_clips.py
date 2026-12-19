"""The clip storage check (SRS §18.5), from the shell:

    python -m app.ops.check_clips           # report only
    python -m app.ops.check_clips --apply   # and mark missing/damaged clips unavailable

On the stand: docker compose exec archive-worker python -m app.ops.check_clips

What it finds and does: services.clip_check. Prints counts and clip IDs,
never storage keys. Exits 0 when all is in order, 1 when anything was
found (applied or not), 2 when the storage or the database cannot be used.
"""

import argparse
import asyncio
import sys
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from sqlalchemy.exc import DBAPIError

from app.archive.storage import ClipStorage, StorageError
from app.config import Settings, get_settings
from app.db.errors import describe
from app.db.session import build_engine, create_session_factory
from app.services.clip_check import ClipCheck, check_clips

# Shown at most per list; the count says how many in all.
SHOWN_IDS = 20


def _ids(found: Sequence[uuid.UUID]) -> str:
    shown = ", ".join(str(clip_id) for clip_id in found[:SHOWN_IDS])
    more = f" and {len(found) - SHOWN_IDS} more" if len(found) > SHOWN_IDS else ""
    return f": {shown}{more}" if found else ""


def report(result: ClipCheck, *, apply: bool) -> list[str]:
    lines = [
        f"available clips checked: {result.checked}",
        f"missing files: {len(result.missing)}{_ids(result.missing)}",
        "damaged files (size or checksum): "
        f"{len(result.damaged)}{_ids(result.damaged)}",
        "missing or damaged but past retention (left to the retention sweep): "
        f"{len(result.due_for_retention)}{_ids(result.due_for_retention)}",
        f"files no clip points to (not deleted): {len(result.orphans)}",
    ]
    if apply:
        lines.append(f"marked unavailable: {len(result.marked)}{_ids(result.marked)}")
    elif result.missing or result.damaged:
        lines.append(
            "nothing changed; --apply marks the missing and damaged clips unavailable"
        )
    return lines


async def run(settings: Settings, *, apply: bool) -> ClipCheck:
    engine = build_engine(settings)
    storage = ClipStorage.from_settings(settings)
    try:
        return await check_clips(
            create_session_factory(engine),
            storage,
            datetime.now(UTC),
            retention=timedelta(days=settings.retention_clips_days),
            apply=apply,
        )
    finally:
        storage.close()
        await engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m app.ops.check_clips",
        description="Check the clip storage against the Clip table (SRS §18.5).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="mark clips whose file is missing or damaged unavailable, with the "
        "reason in the audit",
    )
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(run(get_settings(), apply=args.apply))
    except StorageError as error:
        print(f"clip check: {error}", file=sys.stderr)
        return 2
    except (DBAPIError, OSError) as error:
        # Not "found something": nothing could be checked. Class names only,
        # an SQL error's message holds its parameters.
        print(
            f"clip check: the database cannot be used ({describe(error)})",
            file=sys.stderr,
        )
        return 2
    for line in report(result, apply=args.apply):
        print(line)
    return 1 if result.found_anything else 0


if __name__ == "__main__":
    sys.exit(main())
