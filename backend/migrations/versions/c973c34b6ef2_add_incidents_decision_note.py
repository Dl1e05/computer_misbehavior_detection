"""add incidents.decision_note

The operator's note on confirming (T6) or reason for a false alarm (T7).
Nullable: existing incidents have none, and confirming needs no note.

Revision ID: c973c34b6ef2
Revises: a9b4f4ca2320
Create Date: 2026-12-04 19:43:55.706623

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "c973c34b6ef2"
down_revision: str | Sequence[str] | None = "a9b4f4ca2320"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("incidents", sa.Column("decision_note", sa.String(), nullable=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("incidents", "decision_note")
