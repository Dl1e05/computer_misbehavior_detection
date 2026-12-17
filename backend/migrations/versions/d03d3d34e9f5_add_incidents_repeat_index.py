"""add incidents repeat index

"The open incident of this camera and type from the last 60 s" for the
repeat window (BE-FR-19, OQ-04).

Revision ID: d03d3d34e9f5
Revises: 277628480b33
Create Date: 2026-12-12 21:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "d03d3d34e9f5"
down_revision: str | Sequence[str] | None = "277628480b33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index(
        "ix_incidents_repeat",
        "incidents",
        ["camera_id", "incident_type", "created_received_at"],
        unique=False,
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_incidents_repeat", table_name="incidents")
