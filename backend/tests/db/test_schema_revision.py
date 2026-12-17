"""The app's expected schema version follows the migrations (SRS §18.6)."""

from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory

from app.db.schema import SCHEMA_REVISION

ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


def test_schema_revision_is_the_latest_migration() -> None:
    # A new migration without updating SCHEMA_REVISION would make every
    # health check say wrong_schema after the deployment.
    heads = ScriptDirectory.from_config(Config(ALEMBIC_INI)).get_heads()

    assert heads == [SCHEMA_REVISION]
