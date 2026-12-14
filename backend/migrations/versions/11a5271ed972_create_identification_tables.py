"""create identification tables

Participant face vectors, identification results and face messages that
arrive before their event (SRS §11, §12.2). An identification can only
point to a participant of its own incident (P3), checked by a composite
key. The app may not change a participant vector, and may not delete an
identification: HOS decisions stay on record (§11.5).

Revision ID: 11a5271ed972
Revises: 9343f543e456
Create Date: 2026-12-14 20:30:33.113176

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

# revision identifiers, used by Alembic.
revision: str = "11a5271ed972"
down_revision: str | Sequence[str] | None = "9343f543e456"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # First: the identifications key below refers to it.
    op.create_unique_constraint(
        op.f("uq_participants_id_incident_id"), "participants", ["id", "incident_id"]
    )
    op.create_table(
        "face_message_holds",
        sa.Column("event_id", sa.Uuid(), nullable=False),
        sa.Column("track_id", sa.BigInteger(), nullable=False),
        sa.Column("camera_id", sa.Uuid(), nullable=False),
        sa.Column(
            "snapshot_quality",
            sa.Enum(
                "ok",
                "no_usable_face",
                name="snapshotquality",
                native_enum=False,
                create_constraint=True,
            ),
            nullable=False,
        ),
        sa.Column("quality_score", sa.Double(), nullable=True),
        sa.Column("snapshot_ref", sa.String(), nullable=True),
        sa.Column("embedding", Vector(512), nullable=True),
        sa.Column("embedding_model_version", sa.String(), nullable=True),
        sa.Column("received_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.CheckConstraint(
            "(snapshot_quality = 'ok') = (embedding IS NOT NULL)",
            name=op.f("ck_face_message_holds_embedding_iff_usable"),
        ),
        sa.CheckConstraint(
            "(embedding IS NULL) = (embedding_model_version IS NULL)",
            name=op.f("ck_face_message_holds_embedding_with_model_version"),
        ),
        sa.CheckConstraint(
            "abs(vector_norm(embedding) - 1) <= 0.01",
            name=op.f("ck_face_message_holds_embedding_unit_length"),
        ),
        sa.CheckConstraint(
            "expires_at > received_at",
            name=op.f("ck_face_message_holds_expires_after_received"),
        ),
        sa.CheckConstraint(
            "length(btrim(embedding_model_version)) > 0",
            name=op.f("ck_face_message_holds_model_version_not_blank"),
        ),
        sa.CheckConstraint(
            "quality_score >= 0 AND quality_score <= 1",
            name=op.f("ck_face_message_holds_quality_score_in_range"),
        ),
        sa.CheckConstraint(
            "track_id >= 0", name=op.f("ck_face_message_holds_track_id_not_negative")
        ),
        sa.ForeignKeyConstraint(
            ["camera_id"],
            ["cameras.id"],
            name=op.f("fk_face_message_holds_camera_id_cameras"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_face_message_holds")),
        sa.UniqueConstraint(
            "event_id", "track_id", name=op.f("uq_face_message_holds_event_id_track_id")
        ),
    )
    op.create_index(
        op.f("ix_face_message_holds_camera_id"),
        "face_message_holds",
        ["camera_id"],
        unique=False,
    )
    op.create_index(
        op.f("ix_face_message_holds_expires_at"),
        "face_message_holds",
        ["expires_at"],
        unique=False,
    )
    op.create_table(
        "identifications",
        sa.Column("incident_id", sa.Uuid(), nullable=False),
        sa.Column("participant_id", sa.Uuid(), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "pending",
                "candidate_presented",
                "no_match",
                "ambiguous",
                "no_usable_face",
                "model_version_mismatch",
                "database_unavailable",
                "confirmed",
                "rejected",
                name="identificationstatus",
                native_enum=False,
                create_constraint=True,
            ),
            server_default="pending",
            nullable=False,
        ),
        sa.Column("candidate_person_id", sa.Uuid(), nullable=True),
        sa.Column("score", sa.Double(), nullable=True),
        sa.Column("close_matches", sa.Integer(), nullable=True),
        sa.Column("model_version", sa.String(), nullable=True),
        sa.Column("decided_by", sa.Uuid(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "attempts", sa.Integer(), server_default=sa.text("0"), nullable=False
        ),
        sa.Column("next_attempt_at", sa.DateTime(timezone=True), nullable=True),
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
            "(status = 'ambiguous') = (close_matches IS NOT NULL)",
            name=op.f("ck_identifications_close_matches_iff_ambiguous"),
        ),
        sa.CheckConstraint(
            "(status IN ('ambiguous', 'candidate_presented', 'confirmed', "
            "'no_match', 'rejected')) = (model_version IS NOT NULL)",
            name=op.f("ck_identifications_model_version_iff_compared"),
        ),
        sa.CheckConstraint(
            "(status IN ('candidate_presented', 'confirmed', 'rejected')) = "
            "(candidate_person_id IS NOT NULL AND score IS NOT NULL)",
            name=op.f("ck_identifications_candidate_iff_presented"),
        ),
        sa.CheckConstraint(
            "(status IN ('confirmed', 'rejected')) = "
            "(decided_by IS NOT NULL AND decided_at IS NOT NULL)",
            name=op.f("ck_identifications_decision_iff_decided"),
        ),
        sa.CheckConstraint(
            "next_attempt_at IS NULL OR status IN ('database_unavailable', 'pending')",
            name=op.f("ck_identifications_attempt_only_while_searchable"),
        ),
        sa.CheckConstraint(
            "(decided_by IS NULL) = (decided_at IS NULL)",
            name=op.f("ck_identifications_decision_fields_together"),
        ),
        sa.CheckConstraint(
            "attempts >= 0", name=op.f("ck_identifications_attempts_not_negative")
        ),
        sa.CheckConstraint(
            "candidate_person_id IS NOT NULL OR score IS NULL",
            name=op.f("ck_identifications_score_with_candidate"),
        ),
        sa.CheckConstraint(
            "close_matches >= 2",
            name=op.f("ck_identifications_close_matches_at_least_2"),
        ),
        sa.CheckConstraint(
            "model_version IS NULL OR length(btrim(model_version)) > 0",
            name=op.f("ck_identifications_model_version_not_blank"),
        ),
        sa.CheckConstraint(
            "score >= -1 AND score <= 1", name=op.f("ck_identifications_score_in_range")
        ),
        sa.ForeignKeyConstraint(
            ["candidate_person_id"],
            ["persons.id"],
            name=op.f("fk_identifications_candidate_person_id_persons"),
        ),
        sa.ForeignKeyConstraint(
            ["decided_by"],
            ["users.id"],
            name=op.f("fk_identifications_decided_by_users"),
        ),
        sa.ForeignKeyConstraint(
            ["participant_id", "incident_id"],
            ["participants.id", "participants.incident_id"],
            name=op.f("fk_identifications_participant_id_incident_id_participants"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_identifications")),
        sa.UniqueConstraint(
            "participant_id", name=op.f("uq_identifications_participant_id")
        ),
    )
    op.create_index(
        op.f("ix_identifications_candidate_person_id"),
        "identifications",
        ["candidate_person_id"],
        unique=False,
    )
    op.create_index(
        "ix_identifications_due",
        "identifications",
        ["next_attempt_at"],
        unique=False,
        postgresql_where=sa.text("next_attempt_at IS NOT NULL"),
    )
    op.create_index(
        op.f("ix_identifications_incident_id"),
        "identifications",
        ["incident_id"],
        unique=False,
    )
    op.create_table(
        "participant_embeddings",
        sa.Column("participant_id", sa.Uuid(), nullable=False),
        sa.Column("embedding", Vector(512), nullable=False),
        sa.Column("embedding_model_version", sa.String(), nullable=False),
        sa.Column("quality_score", sa.Double(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "id", sa.Uuid(), server_default=sa.text("gen_random_uuid()"), nullable=False
        ),
        sa.CheckConstraint(
            "abs(vector_norm(embedding) - 1) <= 0.01",
            name=op.f("ck_participant_embeddings_embedding_unit_length"),
        ),
        sa.CheckConstraint(
            "length(btrim(embedding_model_version)) > 0",
            name=op.f("ck_participant_embeddings_model_version_not_blank"),
        ),
        sa.CheckConstraint(
            "quality_score >= 0 AND quality_score <= 1",
            name=op.f("ck_participant_embeddings_quality_score_in_range"),
        ),
        sa.ForeignKeyConstraint(
            ["participant_id"],
            ["participants.id"],
            name=op.f("fk_participant_embeddings_participant_id_participants"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_participant_embeddings")),
        sa.UniqueConstraint(
            "participant_id", name=op.f("uq_participant_embeddings_participant_id")
        ),
    )
    op.execute("REVOKE UPDATE ON participant_embeddings FROM app_runtime")
    op.execute("REVOKE DELETE ON identifications FROM app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("participant_embeddings")
    op.drop_index(op.f("ix_identifications_incident_id"), table_name="identifications")
    op.drop_index(
        "ix_identifications_due",
        table_name="identifications",
        postgresql_where=sa.text("next_attempt_at IS NOT NULL"),
    )
    op.drop_index(
        op.f("ix_identifications_candidate_person_id"), table_name="identifications"
    )
    op.drop_table("identifications")
    op.drop_index(
        op.f("ix_face_message_holds_expires_at"), table_name="face_message_holds"
    )
    op.drop_index(
        op.f("ix_face_message_holds_camera_id"), table_name="face_message_holds"
    )
    op.drop_table("face_message_holds")
    # Last: the identifications key referred to it.
    op.drop_constraint(
        op.f("uq_participants_id_incident_id"), "participants", type_="unique"
    )
