"""create analytics_nodes table

One row per ML node, kept up to date from its heartbeats: whether analytics
is online or lost (SRS §15 F1), and what the node last reported.

Revision ID: 7d7fce7f5bda
Revises: c973c34b6ef2
Create Date: 2026-12-05 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "7d7fce7f5bda"
down_revision: str | Sequence[str] | None = "c973c34b6ef2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out, not imported from the app: a migration must not change when
# the app does.
_ID_FORMAT = "^[A-Za-z0-9._:-]{1,128}$"


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "analytics_nodes",
        sa.Column("node_id", sa.String(), nullable=False),
        sa.Column("run_id", sa.String(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "online",
                "lost",
                name="analyticsnodestatus",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "lost_reason",
            sa.Enum(
                "heartbeat_timeout",
                "node_offline",
                name="analyticslossreason",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=True,
        ),
        sa.Column("status_changed_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_sent_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("model_version", sa.String(), nullable=True),
        sa.Column(
            "cameras",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("dropped_stale", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            f"node_id ~ '{_ID_FORMAT}'", name=op.f("ck_analytics_nodes_node_id_format")
        ),
        sa.CheckConstraint(
            f"run_id ~ '{_ID_FORMAT}'", name=op.f("ck_analytics_nodes_run_id_format")
        ),
        sa.CheckConstraint(
            "(status = 'online') = (lost_reason IS NULL)",
            name=op.f("ck_analytics_nodes_lost_reason_only_when_lost"),
        ),
        sa.CheckConstraint(
            "jsonb_typeof(cameras) = 'array'",
            name=op.f("ck_analytics_nodes_cameras_is_array"),
        ),
        sa.CheckConstraint(
            "dropped_stale >= 0",
            name=op.f("ck_analytics_nodes_dropped_stale_not_negative"),
        ),
        sa.PrimaryKeyConstraint("node_id", name=op.f("pk_analytics_nodes")),
    )
    # The app gets SELECT, INSERT, UPDATE, DELETE through the default
    # privileges (migration dc79901129d9); nothing narrower is needed.


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("analytics_nodes")
