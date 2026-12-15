"""index rows for retention cleanup

The retention sweep (OQ-17) deletes notifications and participants' face
vectors by their creation time, and login sessions by their end (expiry or
logout). The other swept tables were indexed on their time column when
they were made.

Revision ID: 5c2e8a41d7f3
Revises: 1ad89f9508a3
Create Date: 2026-12-15 18:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "5c2e8a41d7f3"
down_revision: str | Sequence[str] | None = "1ad89f9508a3"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_index(
        op.f("ix_notifications_created_at"), "notifications", ["created_at"]
    )
    op.create_index(
        op.f("ix_auth_sessions_expires_at"), "auth_sessions", ["expires_at"]
    )
    op.create_index(
        op.f("ix_auth_sessions_revoked_at"), "auth_sessions", ["revoked_at"]
    )
    op.create_index(
        op.f("ix_participant_embeddings_created_at"),
        "participant_embeddings",
        ["created_at"],
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(
        op.f("ix_participant_embeddings_created_at"),
        table_name="participant_embeddings",
    )
    op.drop_index(op.f("ix_auth_sessions_revoked_at"), table_name="auth_sessions")
    op.drop_index(op.f("ix_auth_sessions_expires_at"), table_name="auth_sessions")
    op.drop_index(op.f("ix_notifications_created_at"), table_name="notifications")
