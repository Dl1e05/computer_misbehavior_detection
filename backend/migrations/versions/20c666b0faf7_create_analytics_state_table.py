"""create analytics_state table

Analytics as last announced to the screens, in exactly one row: every node
status change compares against it under its lock (review #25). Starts as
lost without a reason: no ML node has sent a heartbeat yet.

Revision ID: 20c666b0faf7
Revises: 7d7fce7f5bda
Create Date: 2026-12-07 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "20c666b0faf7"
down_revision: str | Sequence[str] | None = "7d7fce7f5bda"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "analytics_state",
        sa.Column("id", sa.Integer(), autoincrement=False, nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "available",
                "lost",
                name="analyticsstatus",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "reason",
            sa.Enum(
                "heartbeat_timeout",
                "node_offline",
                name="analyticslossreason",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=True,
        ),
        sa.Column("changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("id = 1", name=op.f("ck_analytics_state_single_row")),
        sa.CheckConstraint(
            "status = 'lost' OR reason IS NULL",
            name=op.f("ck_analytics_state_reason_only_when_lost"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_analytics_state")),
    )
    op.execute(
        "INSERT INTO analytics_state (id, status, reason, changed_at) "
        "VALUES (1, 'lost', NULL, now())"
    )
    # The one row stays the one row: the app reads and updates it only.
    op.execute("REVOKE INSERT, DELETE ON analytics_state FROM app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("analytics_state")
