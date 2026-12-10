"""create clock_skew_records table

An accepted event whose occurred_at and received_at differ by more than
CLOCK_SKEW_WARN_SECONDS is recorded for diagnostics (SRS §6.6, BE-FR-29).

Revision ID: b92822e96a81
Revises: 244e5588b940
Create Date: 2026-12-10 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b92822e96a81"
down_revision: str | Sequence[str] | None = "244e5588b940"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "clock_skew_records",
        sa.Column("camera_id", sa.Uuid(), nullable=False),
        sa.Column("event_id", sa.Uuid(), nullable=False),
        sa.Column("occurred_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "skew_seconds",
            sa.Numeric(asdecimal=False),
            sa.Computed(
                "EXTRACT(EPOCH FROM received_at - occurred_at)", persisted=True
            ),
            nullable=False,
        ),
        sa.Column(
            "id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.ForeignKeyConstraint(
            ["camera_id"],
            ["cameras.id"],
            name=op.f("fk_clock_skew_records_camera_id_cameras"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_clock_skew_records")),
        sa.UniqueConstraint("event_id", name=op.f("uq_clock_skew_records_event_id")),
    )
    op.create_index(
        op.f("ix_clock_skew_records_camera_id"),
        "clock_skew_records",
        ["camera_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_clock_skew_records_received_at"),
        "clock_skew_records",
        ["received_at"],
        unique=False,
    )
    # A record is a fact about one event: the app writes and reads it, never
    # changes it. Deleting old ones stays possible (retention, OQ-17).
    op.execute("REVOKE UPDATE ON clock_skew_records FROM app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        op.f("ix_clock_skew_records_received_at"), table_name="clock_skew_records"
    )
    op.drop_index(
        op.f("ix_clock_skew_records_camera_id"), table_name="clock_skew_records"
    )
    op.drop_table("clock_skew_records")
