import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, ForeignKey, Index, Text, func, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, EntityMixin, IdMixin
from app.domain.face import EMBEDDING_DIM, ConsentStatus, PersonStatus


class Person(EntityMixin, Base):
    """A Face DB record (SRS §12.2). Never deleted: removal is a tombstone."""

    __tablename__ = "persons"
    __table_args__ = (
        # Searchable only through a consent (§11.8): the pointer must be set.
        CheckConstraint(
            "NOT search_enabled OR active_consent_id IS NOT NULL",
            name="search_needs_consent",
        ),
        # A removed person keeps no label and is never searched.
        CheckConstraint(
            "status <> 'removed' OR (NOT search_enabled AND display_label IS NULL)",
            name="removed_is_empty",
        ),
        CheckConstraint(
            "status = 'removed' OR length(btrim(coalesce(display_label, ''))) > 0",
            name="active_has_label",
        ),
        CheckConstraint(
            "(status = 'removed') = (removed_at IS NOT NULL)",
            name="removed_at_with_status",
        ),
    )

    # Only what the permitted use needs (ТЗ §10.1); None once removed.
    display_label: Mapped[str | None]
    # The consent that currently allows search; the real link is
    # Consent.person_id. No FK, as in the SRS: kept in step in the same
    # transaction as every consent change.
    active_consent_id: Mapped[uuid.UUID | None]
    search_enabled: Mapped[bool] = mapped_column(server_default=text("false"))
    status: Mapped[PersonStatus] = mapped_column(
        server_default=PersonStatus.ACTIVE.value
    )
    created_by: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id"))
    removed_at: Mapped[datetime | None]


class Consent(EntityMixin, Base):
    """A person's consent (SRS §12.2, ТЗ §10.1). Never deleted: a legal record."""

    __tablename__ = "consents"
    __table_args__ = (
        CheckConstraint("length(btrim(basis)) > 0", name="basis_not_blank"),
        CheckConstraint(
            "length(btrim(confirmation_ref)) > 0", name="confirmation_not_blank"
        ),
        CheckConstraint("cardinality(scope) > 0", name="scope_not_empty"),
        CheckConstraint("expires_at > granted_at", name="expires_after_granted"),
        CheckConstraint(
            "(status = 'revoked') = (revoked_at IS NOT NULL)",
            name="revoked_at_with_status",
        ),
    )

    # None until a person is created with it (the consent comes first, so
    # no person ever exists without one); then never changed.
    person_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("persons.id"), index=True
    )
    basis: Mapped[str]
    granted_at: Mapped[datetime]
    # e.g. ["identification"].
    scope: Mapped[list[str]] = mapped_column(ARRAY(Text))
    expires_at: Mapped[datetime]
    status: Mapped[ConsentStatus] = mapped_column(
        server_default=ConsentStatus.VALID.value
    )
    revoked_at: Mapped[datetime | None]
    # Where the signed consent can be found; not the document itself.
    confirmation_ref: Mapped[str]


class FaceEmbedding(IdMixin, Base):
    """A face vector of a person (SRS §12.2, §12.4). Never returned by the API.

    Inserted only for a searchable person: a trigger checks it (ТЗ §10.3),
    and locks the person row while it does, so a revocation running at the
    same time either sees the new vector (and deletes it) or makes the
    insert fail. The app may not UPDATE these rows.
    """

    __tablename__ = "face_embeddings"
    __table_args__ = (
        CheckConstraint(
            "length(btrim(model_version)) > 0", name="model_version_not_blank"
        ),
        # Unit length, as the ML contract promises (1 ± 0.01): cosine
        # distance then compares directions only.
        CheckConstraint(
            "abs(vector_norm(vector) - 1) <= 0.01", name="vector_unit_length"
        ),
        Index(
            "ix_face_embeddings_vector_hnsw",
            "vector",
            postgresql_using="hnsw",
            postgresql_ops={"vector": "vector_cosine_ops"},
        ),
    )

    # Deleted with their person only by the schema owner; the app deletes
    # vectors itself (revocation, removal).
    person_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("persons.id", ondelete="CASCADE"), index=True
    )
    vector: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    model_version: Mapped[str]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
