"""add deleted clip state

Clip retention (SRS §13.10, OQ-17) deletes a clip's file and keeps its
record as deleted; the incident's clip_state says so too. A deleted record
points to no file. The sweep finds the available clips, oldest first,
through a partial index. Written by hand: autogenerate does not compare
CHECK bodies.

Revision ID: 7e3b9c5a2d14
Revises: 5c2e8a41d7f3
Create Date: 2026-12-15 20:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "7e3b9c5a2d14"
down_revision: str | Sequence[str] | None = "5c2e8a41d7f3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_CLIP_STATES = "ck_clips_cliprecordstate"
_INCIDENT_CLIP_STATES = "ck_incidents_clipstate"
_NO_FILE = "ck_clips_deleted_has_no_file"
_OLD_CLIP_STATES = "'pending', 'available', 'unavailable', 'error'"
_OLD_INCIDENT_CLIP_STATES = "'pending', 'available', 'unavailable', 'not_required'"


def _replace(clip_states: str, incident_clip_states: str) -> None:
    # op.f: the names are final, not to be run through the naming convention.
    op.drop_constraint(op.f(_CLIP_STATES), "clips", type_="check")
    op.drop_constraint(op.f(_INCIDENT_CLIP_STATES), "incidents", type_="check")
    op.create_check_constraint(op.f(_CLIP_STATES), "clips", f"state IN ({clip_states})")
    op.create_check_constraint(
        op.f(_INCIDENT_CLIP_STATES),
        "incidents",
        f"clip_state IN ({incident_clip_states})",
    )


def upgrade() -> None:
    """Upgrade schema."""
    _replace(
        f"{_OLD_CLIP_STATES}, 'deleted'", f"{_OLD_INCIDENT_CLIP_STATES}, 'deleted'"
    )
    op.create_check_constraint(
        op.f(_NO_FILE),
        "clips",
        "state <> 'deleted' "
        "OR (location IS NULL AND size_bytes IS NULL AND checksum IS NULL)",
    )
    op.create_index(
        "ix_clips_available",
        "clips",
        ["end_at"],
        postgresql_where=sa.text("state = 'available'"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        "ix_clips_available",
        table_name="clips",
        postgresql_where=sa.text("state = 'available'"),
    )
    # Fails if a clip was deleted already: its record is history, which a
    # downgrade must not lose or rewrite.
    op.drop_constraint(op.f(_NO_FILE), "clips", type_="check")
    _replace(_OLD_CLIP_STATES, _OLD_INCIDENT_CLIP_STATES)
