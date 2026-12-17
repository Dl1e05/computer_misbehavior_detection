"""add auth sessions and login lock

Login sessions (only an HMAC of each token is stored), a failed-login count
and lock on users, and "user" as an audit object type (failed logins).

Revision ID: a9b4f4ca2320
Revises: 50397a809a4f
Create Date: 2026-11-30 19:52:53.739311

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a9b4f4ca2320"
down_revision: str | Sequence[str] | None = "50397a809a4f"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out, not built from AuditObjectType: a migration must not change
# when the enum does.
_OBJECT_TYPES_BEFORE = (
    "'incident', 'participant', 'identification', 'person', "
    "'consent', 'clip', 'camera', 'zone', 'event'"
)
_OBJECT_TYPES_AFTER = _OBJECT_TYPES_BEFORE + ", 'user'"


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
    op.create_table(
        "auth_sessions",
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("token_hash", sa.String(), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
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
        sa.Column("version", sa.Integer(), server_default=sa.text("1"), nullable=False),
        sa.CheckConstraint(
            "token_hash ~ '^[0-9a-f]{64}$'",
            name=op.f("ck_auth_sessions_token_hash_sha256"),
        ),
        sa.CheckConstraint(
            "expires_at > created_at",
            name=op.f("ck_auth_sessions_expires_after_created"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_auth_sessions_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_auth_sessions")),
        sa.UniqueConstraint("token_hash", name=op.f("uq_auth_sessions_token_hash")),
    )
    op.create_index(
        op.f("ix_auth_sessions_user_id"), "auth_sessions", ["user_id"], unique=False
    )
    op.add_column(
        "users",
        sa.Column(
            "failed_logins", sa.Integer(), server_default=sa.text("0"), nullable=False
        ),
    )
    op.add_column(
        "users", sa.Column("locked_until", sa.DateTime(timezone=True), nullable=True)
    )
    # Autogenerate does not see CHECKs on existing tables; written by hand.
    op.create_check_constraint(
        op.f("ck_users_failed_logins_not_negative"), "users", "failed_logins >= 0"
    )
    _replace_object_type_check(_OBJECT_TYPES_AFTER)


def downgrade() -> None:
    """Downgrade schema."""
    # Fails if the audit already has "user" entries: the audit is append-only,
    # so a downgrade must not break or lose them.
    _replace_object_type_check(_OBJECT_TYPES_BEFORE)
    # Dropping the column also drops its CHECK.
    op.drop_column("users", "locked_until")
    op.drop_column("users", "failed_logins")
    op.drop_index(op.f("ix_auth_sessions_user_id"), table_name="auth_sessions")
    op.drop_table("auth_sessions")
