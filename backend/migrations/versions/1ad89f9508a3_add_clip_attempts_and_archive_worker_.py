"""add clip attempts and archive worker status

The archive worker's queue on clips (attempts, next_attempt_at, an index on
the pending ones), and its health report in worker_status: the new worker
name and what each worker checks (media server, clip storage, Face DB).
CHECK bodies written by hand: autogenerate does not compare them.

Revision ID: 1ad89f9508a3
Revises: b5d81c3e9f02
Create Date: 2026-12-15 14:55:54.803814

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "1ad89f9508a3"
down_revision: str | Sequence[str] | None = "b5d81c3e9f02"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_WORKER_CHECKS = {
    "ck_worker_status_media_server_only_for_archive": (
        "(worker = 'archive') = (media_server_reachable IS NOT NULL)"
    ),
    "ck_worker_status_clip_storage_only_for_archive": (
        "(worker = 'archive') = (clip_storage_reachable IS NOT NULL)"
    ),
    "ck_worker_status_face_db_only_for_timers": (
        "worker = 'timers' OR face_db_available IS NULL"
    ),
}
_CLIP_CHECKS = {
    "ck_clips_attempts_not_negative": "attempts >= 0",
    "ck_clips_attempt_only_while_pending": (
        "state = 'pending' OR next_attempt_at IS NULL"
    ),
}
_WORKER_NAME = "ck_worker_status_workername"


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "clips", sa.Column("attempts", sa.Integer(), server_default="0", nullable=False)
    )
    op.add_column(
        "clips", sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True)
    )
    op.create_index(
        "ix_clips_pending",
        "clips",
        ["end_at"],
        unique=False,
        postgresql_where=sa.text("state = 'pending'"),
    )
    for name, condition in _CLIP_CHECKS.items():
        op.create_check_constraint(op.f(name), "clips", condition)

    # "archive" is longer than the old names: the column grows with the set.
    op.drop_constraint(op.f(_WORKER_NAME), "worker_status", type_="check")
    op.alter_column(
        "worker_status",
        "worker",
        type_=sa.String(length=7),
        existing_type=sa.String(length=6),
        existing_nullable=False,
    )
    op.create_check_constraint(
        op.f(_WORKER_NAME),
        "worker_status",
        "worker IN ('events', 'timers', 'archive')",
    )
    for column in (
        "media_server_reachable",
        "clip_storage_reachable",
        "face_db_available",
    ):
        op.add_column("worker_status", sa.Column(column, sa.Boolean(), nullable=True))
    for name, condition in _WORKER_CHECKS.items():
        op.create_check_constraint(op.f(name), "worker_status", condition)


def downgrade() -> None:
    """Downgrade schema."""
    # A health report only: the worker writes it again.
    op.execute("DELETE FROM worker_status WHERE worker = 'archive'")
    for name in _WORKER_CHECKS:
        op.drop_constraint(op.f(name), "worker_status", type_="check")
    for column in (
        "face_db_available",
        "clip_storage_reachable",
        "media_server_reachable",
    ):
        op.drop_column("worker_status", column)
    op.drop_constraint(op.f(_WORKER_NAME), "worker_status", type_="check")
    op.alter_column(
        "worker_status",
        "worker",
        type_=sa.String(length=6),
        existing_type=sa.String(length=7),
        existing_nullable=False,
    )
    op.create_check_constraint(
        op.f(_WORKER_NAME), "worker_status", "worker IN ('events', 'timers')"
    )

    for name in _CLIP_CHECKS:
        op.drop_constraint(op.f(name), "clips", type_="check")
    op.drop_index(
        "ix_clips_pending",
        table_name="clips",
        postgresql_where=sa.text("state = 'pending'"),
    )
    op.drop_column("clips", "next_attempt_at")
    op.drop_column("clips", "attempts")
