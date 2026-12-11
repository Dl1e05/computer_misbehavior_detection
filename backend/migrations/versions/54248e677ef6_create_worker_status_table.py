"""create worker_status table

One row per background worker, written by the worker itself every few
seconds: the health endpoint reads whether it runs and, for the events
worker, whether it is connected to the broker (SRS §8.10, §18.6, BE-FR-09).

Revision ID: 54248e677ef6
Revises: 20c666b0faf7
Create Date: 2026-12-07 15:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "54248e677ef6"
down_revision: str | Sequence[str] | None = "20c666b0faf7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "worker_status",
        sa.Column(
            "worker",
            sa.Enum(
                "events",
                "timers",
                name="workername",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reported_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("broker_connected", sa.Boolean(), nullable=True),
        sa.Column("last_event_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "(worker = 'events') = (broker_connected IS NOT NULL)",
            name=op.f("ck_worker_status_broker_only_for_events"),
        ),
        sa.CheckConstraint(
            "worker = 'events' OR last_event_at IS NULL",
            name=op.f("ck_worker_status_last_event_only_for_events"),
        ),
        sa.PrimaryKeyConstraint("worker", name=op.f("pk_worker_status")),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("worker_status")
