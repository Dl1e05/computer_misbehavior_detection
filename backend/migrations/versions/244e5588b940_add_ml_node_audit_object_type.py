"""add ml_node audit object type

An Administrator may remove a retired ML node (SRS §15 F1); the removal is
audited under the node.

Revision ID: 244e5588b940
Revises: 624a6b1a9ce3
Create Date: 2026-12-07 19:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "244e5588b940"
down_revision: str | Sequence[str] | None = "624a6b1a9ce3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out, not built from AuditObjectType: a migration must not change
# when the enum does. "ml_node" fits the column: VARCHAR(14), the length of
# "identification".
_OBJECT_TYPES_BEFORE = (
    "'incident', 'participant', 'identification', 'person', "
    "'consent', 'clip', 'camera', 'zone', 'event', 'user'"
)
_OBJECT_TYPES_AFTER = _OBJECT_TYPES_BEFORE + ", 'ml_node'"


def _replace_object_type_check(values: str) -> None:
    # Postgres cannot change a CHECK in place, so it is replaced as a whole.
    op.drop_constraint(
        op.f("ck_audit_entries_auditobjecttype"), "audit_entries", type_="check"
    )
    op.create_check_constraint(
        op.f("ck_audit_entries_auditobjecttype"),
        "audit_entries",
        f"object_type IN ({values})",
    )


def upgrade() -> None:
    """Upgrade schema."""
    _replace_object_type_check(_OBJECT_TYPES_AFTER)


def downgrade() -> None:
    """Downgrade schema."""
    # Fails while an ml_node entry exists: the audit is append-only, so the
    # entries are not deleted to make the downgrade pass.
    _replace_object_type_check(_OBJECT_TYPES_BEFORE)
