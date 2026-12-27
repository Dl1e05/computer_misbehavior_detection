# ruff: noqa: S608 - the SQL here is fixed test text, never input
"""The object_taken migration lets the new type in, MEDIUM only (821ff4a8c6ae)."""

from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.exc import IntegrityError
from tests.db.conftest import Psql

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"
BEFORE = "b4d61e0c93a7"

CAMERA = (
    "INSERT INTO cameras (code, name, source_type, source_ref) "
    "VALUES ('cam-1', 'Camera', 'rtsp', 'rtsp://media-server/cam-1')"
)


def incident(incident_type: str, severity: str) -> str:
    return (
        "INSERT INTO incidents (incident_type, severity, status, camera_id, "
        "occurred_at, created_received_at, alarm_received_at, model_version) "
        f"SELECT '{incident_type}', '{severity}', 'NEW', id, "
        "'2026-01-01T00:00:00Z', '2026-01-01T00:00:01Z', '2026-01-01T00:00:01Z', "
        "'m-1' FROM cameras"
    )


def test_a_taken_thing_is_stored_as_medium_and_kept_on_the_way_down(
    fresh_db: Psql,
) -> None:
    config = Config(ALEMBIC_INI)
    command.upgrade(config, BEFORE)
    fresh_db(CAMERA)
    with pytest.raises(AssertionError, match="ck_incidents_incidenttype"):
        fresh_db(incident("object_taken", "MEDIUM"))

    command.upgrade(config, "head")
    fresh_db(incident("object_taken", "MEDIUM"))
    with pytest.raises(AssertionError, match="ck_incidents_severity_matches_type"):
        fresh_db(incident("object_taken", "HIGH"))

    # The incident is history: the downgrade refuses rather than lose it.
    with pytest.raises(IntegrityError, match="ck_incidents_incidenttype"):
        command.downgrade(config, BEFORE)
    fresh_db("DELETE FROM incidents")
    command.downgrade(config, BEFORE)
    with pytest.raises(AssertionError, match="ck_incidents_incidenttype"):
        fresh_db(incident("object_taken", "MEDIUM"))
    with pytest.raises(AssertionError, match="ck_incidents_severity_matches_type"):
        fresh_db(incident("fall", "MEDIUM"))
    fresh_db(incident("fall", "HIGH"))
