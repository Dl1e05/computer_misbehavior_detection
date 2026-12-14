"""add identification notification kind

identification.updated is logged in notifications like the other incident
messages (SRS §9.3). The kind column is as long as the longest kind, so it
grows too. Written by hand: autogenerate does not compare CHECK bodies.

Revision ID: b5d81c3e9f02
Revises: 11a5271ed972
Create Date: 2026-12-14 22:10:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "b5d81c3e9f02"
down_revision: str | Sequence[str] | None = "11a5271ed972"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_KINDS = "ck_notifications_notificationkind"
_INCIDENT_ID = "ck_notifications_incident_id_iff_incident_kind"
_OLD_KINDS = (
    "'suspicion', 'alarm', 'escalation', 'incident_update', "
    "'camera_status', 'analytics_status'"
)
_OLD_INCIDENT_KINDS = "'alarm', 'escalation', 'incident_update', 'suspicion'"


def _replace(kinds: str, incident_kinds: str) -> None:
    # op.f: the names are final, not to be run through the naming convention.
    op.drop_constraint(op.f(_KINDS), "notifications", type_="check")
    op.drop_constraint(op.f(_INCIDENT_ID), "notifications", type_="check")
    op.create_check_constraint(op.f(_KINDS), "notifications", f"kind IN ({kinds})")
    op.create_check_constraint(
        op.f(_INCIDENT_ID),
        "notifications",
        f"(kind IN ({incident_kinds})) = (incident_id IS NOT NULL)",
    )


def upgrade() -> None:
    """Upgrade schema."""
    op.alter_column(
        "notifications",
        "kind",
        type_=sa.String(length=21),
        existing_type=sa.String(length=16),
        existing_nullable=False,
    )
    _replace(
        f"{_OLD_KINDS}, 'identification_update'",
        "'alarm', 'escalation', 'identification_update', 'incident_update', "
        "'suspicion'",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DELETE FROM notifications WHERE kind = 'identification_update'")
    _replace(_OLD_KINDS, _OLD_INCIDENT_KINDS)
    op.alter_column(
        "notifications",
        "kind",
        type_=sa.String(length=16),
        existing_type=sa.String(length=21),
        existing_nullable=False,
    )
