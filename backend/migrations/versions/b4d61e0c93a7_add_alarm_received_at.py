"""add alarm received at

When BE received the event that made an incident an alarm: the detection,
or a fight's confirmation (T3). The alarm latency report counts from it to
the realtime send (BE-NFR-03, T-NFR-02). A fight's confirmation time was
not kept before, so earlier fights stay without one; every other alarm was
made by its first event, so it gets created_received_at.

Revision ID: b4d61e0c93a7
Revises: 7e3b9c5a2d14
Create Date: 2026-12-19 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b4d61e0c93a7"
down_revision: str | Sequence[str] | None = "7e3b9c5a2d14"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_NEVER_ALARMED = "('NOT_CONFIRMED', 'SUSPECTED')"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "incidents",
        sa.Column("alarm_received_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.execute(
        "UPDATE incidents SET alarm_received_at = created_received_at "
        "WHERE incident_type <> 'fight' "
        "AND status NOT IN ('NOT_CONFIRMED', 'SUSPECTED')"
    )
    op.create_check_constraint(
        op.f("ck_incidents_alarm_received_only_for_alarms"),
        "incidents",
        f"alarm_received_at IS NULL OR status NOT IN {_NEVER_ALARMED}",
    )
    op.create_check_constraint(
        op.f("ck_incidents_alarm_received_after_creation"),
        "incidents",
        "alarm_received_at >= created_received_at",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint(
        op.f("ck_incidents_alarm_received_after_creation"), "incidents", type_="check"
    )
    op.drop_constraint(
        op.f("ck_incidents_alarm_received_only_for_alarms"), "incidents", type_="check"
    )
    op.drop_column("incidents", "alarm_received_at")
