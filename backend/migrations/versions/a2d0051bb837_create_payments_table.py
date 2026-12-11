"""create payments table

Landing purchases Stripe confirmed as paid, written by the signed webhook
(landing/BILLING.md). One row per Checkout Session.

Revision ID: a2d0051bb837
Revises: 277628480b33
Create Date: 2026-12-11 11:18:50.530228

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "a2d0051bb837"
down_revision: str | Sequence[str] | None = "277628480b33"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "payments",
        sa.Column("checkout_session_id", sa.String(), nullable=False),
        sa.Column(
            "plan",
            sa.Enum(
                "start",
                "campus",
                "network",
                name="plan",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column(
            "period",
            sa.Enum(
                "month",
                "year",
                name="period",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("cameras", sa.Integer(), nullable=False),
        sa.Column("organization", sa.String(), nullable=False),
        sa.Column("email", sa.String(), nullable=True),
        sa.Column("amount_minor", sa.Integer(), nullable=False),
        sa.Column("currency", sa.String(), nullable=False),
        sa.Column("payment_intent_id", sa.String(), nullable=True),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.CheckConstraint(
            "amount_minor > 0", name=op.f("ck_payments_amount_positive")
        ),
        sa.CheckConstraint("cameras > 0", name=op.f("ck_payments_cameras_positive")),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_payments")),
        sa.UniqueConstraint(
            "checkout_session_id", name=op.f("uq_payments_checkout_session_id")
        ),
    )
    # A payment is a fact Stripe reported: the app records and reads it,
    # never edits it. Refunds, when they exist, get their own rows.
    op.execute("REVOKE UPDATE ON payments FROM app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("payments")
