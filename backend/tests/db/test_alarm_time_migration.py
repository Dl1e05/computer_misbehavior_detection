"""The alarm time migration fills what it can know (b4d61e0c93a7)."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from tests.db.conftest import Psql

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
BEFORE = "7e3b9c5a2d14"


def test_alarms_get_their_first_event_and_fights_stay_unknown(
    fresh_db: Psql,
) -> None:
    config = Config(ALEMBIC_INI)
    command.upgrade(config, BEFORE)
    fresh_db(
        "INSERT INTO cameras (code, name, source_type, source_ref) "
        "VALUES ('cam-1', 'Camera', 'rtsp', 'rtsp://media-server/cam-1');"
        "INSERT INTO incidents (incident_type, severity, status, camera_id, "
        "occurred_at, created_received_at, model_version, episode_id, measures) "
        "SELECT kind, severity, status, (SELECT id FROM cameras), "
        "'2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z', 'm-1', episode, 'Done' "
        "FROM (VALUES "
        "('fall', 'HIGH', 'NEW', NULL), "
        "('fire', 'CRITICAL', 'CLOSED', NULL), "
        "('fight', 'CRITICAL', 'CONFIRMED', 'e-1'), "
        "('fight', 'CRITICAL', 'SUSPECTED', 'e-2'), "
        "('fight', 'CRITICAL', 'NOT_CONFIRMED', 'e-3')"
        ") AS made (kind, severity, status, episode)"
    )

    command.upgrade(config, "head")

    rows = fresh_db(
        "SELECT incident_type || ' ' || status || ' ' || "
        "coalesce(to_char(alarm_received_at AT TIME ZONE 'UTC', 'HH24:MI:SS'), '-') "
        "FROM incidents"
    )
    assert sorted(rows.splitlines()) == [
        "fall NEW 00:00:01",
        # The confirmation time of an earlier fight was never kept.
        "fight CONFIRMED -",
        "fight NOT_CONFIRMED -",
        "fight SUSPECTED -",
        "fire CLOSED 00:00:01",
    ]

    command.downgrade(config, BEFORE)
    assert (
        fresh_db(
            "SELECT count(*) FROM information_schema.columns "
            "WHERE table_name = 'incidents' AND column_name = 'alarm_received_at'"
        )
        == "0"
    )
