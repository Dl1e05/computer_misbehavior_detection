"""create face db tables

Persons, their consents and face vectors (SRS §8.8, §11.8, §12.2, §12.4).
A vector is accepted only for a person a consent lets be searched: checked
by the app and by a trigger here (ТЗ §10.3). The app may not delete persons
or consents (a removed person is a tombstone; a consent is a legal record)
and may not change a vector.

Revision ID: 9343f543e456
Revises: d03d3d34e9f5
Create Date: 2026-12-12 21:41:22.887608

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "9343f543e456"
down_revision: str | Sequence[str] | None = "d03d3d34e9f5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "persons",
        sa.Column("display_label", sa.String(), nullable=True),
        sa.Column("active_consent_id", sa.Uuid(), nullable=True),
        sa.Column(
            "search_enabled",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.Enum(
                "active",
                "removed",
                name="personstatus",
                native_enum=False,
                create_constraint=True,
            ),
            server_default="active",
            nullable=False,
        ),
        sa.Column("created_by", sa.Uuid(), nullable=False),
        sa.Column("removed_at", sa.DateTime(timezone=True), nullable=True),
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
            "(status = 'removed') = (removed_at IS NOT NULL)",
            name=op.f("ck_persons_removed_at_with_status"),
        ),
        sa.CheckConstraint(
            "status <> 'removed' OR (NOT search_enabled AND display_label IS NULL)",
            name=op.f("ck_persons_removed_is_empty"),
        ),
        sa.CheckConstraint(
            "status = 'removed' OR length(btrim(coalesce(display_label, ''))) > 0",
            name=op.f("ck_persons_active_has_label"),
        ),
        sa.CheckConstraint(
            "NOT search_enabled OR active_consent_id IS NOT NULL",
            name=op.f("ck_persons_search_needs_consent"),
        ),
        sa.ForeignKeyConstraint(
            ["created_by"], ["users.id"], name=op.f("fk_persons_created_by_users")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_persons")),
    )
    op.create_table(
        "consents",
        sa.Column("person_id", sa.Uuid(), nullable=True),
        sa.Column("basis", sa.String(), nullable=False),
        sa.Column("granted_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("scope", postgresql.ARRAY(sa.Text()), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column(
            "status",
            sa.Enum(
                "valid",
                "revoked",
                "expired",
                name="consentstatus",
                native_enum=False,
                create_constraint=True,
            ),
            server_default="valid",
            nullable=False,
        ),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("confirmation_ref", sa.String(), nullable=False),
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
            "(status = 'revoked') = (revoked_at IS NOT NULL)",
            name=op.f("ck_consents_revoked_at_with_status"),
        ),
        sa.CheckConstraint(
            "cardinality(scope) > 0", name=op.f("ck_consents_scope_not_empty")
        ),
        sa.CheckConstraint(
            "expires_at > granted_at", name=op.f("ck_consents_expires_after_granted")
        ),
        sa.CheckConstraint(
            "length(btrim(basis)) > 0", name=op.f("ck_consents_basis_not_blank")
        ),
        sa.CheckConstraint(
            "length(btrim(confirmation_ref)) > 0",
            name=op.f("ck_consents_confirmation_not_blank"),
        ),
        sa.ForeignKeyConstraint(
            ["person_id"], ["persons.id"], name=op.f("fk_consents_person_id_persons")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_consents")),
    )
    op.create_index(
        op.f("ix_consents_person_id"), "consents", ["person_id"], unique=False
    )
    op.create_table(
        "face_embeddings",
        sa.Column("person_id", sa.Uuid(), nullable=False),
        sa.Column("vector", Vector(512), nullable=False),
        sa.Column("model_version", sa.String(), nullable=False),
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
            "abs(vector_norm(vector) - 1) <= 0.01",
            name=op.f("ck_face_embeddings_vector_unit_length"),
        ),
        sa.CheckConstraint(
            "length(btrim(model_version)) > 0",
            name=op.f("ck_face_embeddings_model_version_not_blank"),
        ),
        sa.ForeignKeyConstraint(
            ["person_id"],
            ["persons.id"],
            name=op.f("fk_face_embeddings_person_id_persons"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_face_embeddings")),
    )
    op.create_index(
        op.f("ix_face_embeddings_person_id"),
        "face_embeddings",
        ["person_id"],
        unique=False,
    )
    op.create_index(
        "ix_face_embeddings_vector_hnsw",
        "face_embeddings",
        ["vector"],
        unique=False,
        postgresql_using="hnsw",
        postgresql_ops={"vector": "vector_cosine_ops"},
    )
    # FOR SHARE: holds the person row until this insert commits, so a
    # revocation (which updates the person first) either waits and then
    # deletes the new vector, or has already committed and this fails.
    # search_enabled alone is enough: a removed person is never searchable
    # (ck_persons_removed_is_empty).
    op.execute(
        """
        CREATE FUNCTION face_embedding_needs_consent() RETURNS trigger
        LANGUAGE plpgsql AS $$
        BEGIN
            PERFORM 1 FROM persons
            WHERE id = NEW.person_id AND search_enabled
            FOR SHARE;
            IF NOT FOUND THEN
                RAISE EXCEPTION
                    'face embedding needs a person with a valid consent'
                    USING ERRCODE = 'check_violation';
            END IF;
            RETURN NEW;
        END
        $$
        """
    )
    op.execute(
        "CREATE TRIGGER face_embeddings_need_consent "
        "BEFORE INSERT OR UPDATE ON face_embeddings "
        "FOR EACH ROW EXECUTE FUNCTION face_embedding_needs_consent()"
    )
    op.execute("REVOKE DELETE ON persons, consents FROM app_runtime")
    op.execute("REVOKE UPDATE ON face_embeddings FROM app_runtime")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("DROP TRIGGER face_embeddings_need_consent ON face_embeddings")
    op.execute("DROP FUNCTION face_embedding_needs_consent()")
    op.drop_index(
        "ix_face_embeddings_vector_hnsw",
        table_name="face_embeddings",
        postgresql_using="hnsw",
        postgresql_ops={"vector": "vector_cosine_ops"},
    )
    op.drop_index(op.f("ix_face_embeddings_person_id"), table_name="face_embeddings")
    op.drop_table("face_embeddings")
    op.drop_index(op.f("ix_consents_person_id"), table_name="consents")
    op.drop_table("consents")
    op.drop_table("persons")
