"""add audit_entries actor index

"My own entries, newest first" for the audit view (SRS §8.9, row 21).

Revision ID: 277628480b33
Revises: b92822e96a81
Create Date: 2026-12-10 15:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "277628480b33"
down_revision: str | Sequence[str] | None = "b92822e96a81"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index(
        "ix_audit_entries_actor", "audit_entries", ["actor_id", "id"], unique=False
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ix_audit_entries_actor", table_name="audit_entries")
