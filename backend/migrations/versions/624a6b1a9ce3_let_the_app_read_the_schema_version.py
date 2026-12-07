"""let the app read the schema version

The health check compares the recorded version with the one the app was
built for (SRS §18.6). Reading only: changing it stays with migrations.

Revision ID: 624a6b1a9ce3
Revises: 54248e677ef6
Create Date: 2026-12-07 17:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "624a6b1a9ce3"
down_revision: str | Sequence[str] | None = "54248e677ef6"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("GRANT SELECT ON alembic_version TO app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("REVOKE SELECT ON alembic_version FROM app_runtime")
