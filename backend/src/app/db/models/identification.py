import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, EntityMixin, IdMixin
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import (
    CANDIDATE_STATUSES,
    COMPARED_STATUSES,
    DECIDED_STATUSES,
    SEARCHABLE_STATUSES,
    IdentificationStatus,
    SnapshotQuality,
)


def _in(statuses: frozenset[IdentificationStatus]) -> str:
    # Sorted, so the text (and the migration) does not change between runs.
    return "status IN ({})".format(
        ", ".join(f"'{status.value}'" for status in sorted(statuses))
    )


# Unit length, as for Face DB vectors (ML contract: 1 ± 0.01).
_UNIT_LENGTH = "abs(vector_norm(embedding) - 1) <= 0.01"
_QUALITY_SCORE = "quality_score >= 0 AND quality_score <= 1"


class ParticipantEmbedding(IdMixin, Base):
    """The face vector of an incident participant (SRS §12.2, proposed name).

    The query side of a search: it belongs to an incident and is never
    searched itself. Never returned by the API. The app may not change it,
    only delete it (retention, OQ-17).
    """

    __tablename__ = "participant_embeddings"
    __table_args__ = (
        CheckConstraint(
            "length(btrim(embedding_model_version)) > 0",
            name="model_version_not_blank",
        ),
        CheckConstraint(_UNIT_LENGTH, name="embedding_unit_length"),
        CheckConstraint(_QUALITY_SCORE, name="quality_score_in_range"),
    )

    # One per participant: ML sends one face message per (event, track); a
    # repeat of the same track keeps the first.
    participant_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("participants.id", ondelete="CASCADE"), unique=True
    )
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model_version: Mapped[str]
    # ML's measure of the face crop (0..1); not an identity score.
    quality_score: Mapped[float | None]
    # Indexed for retention cleanup (OQ-17).
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), index=True)


class Identification(EntityMixin, Base):
    """One search for one participant and its result (SRS §11.3, §12.2).

    Never deleted by the app: confirmations and rejections are part of the
    audit trail (§11.5). The version column guards the Head of Security's
    decision against a search finishing at the same moment.
    """

    __tablename__ = "identifications"
    __table_args__ = (
        # P3 in the schema: the participant belongs to this incident.
        ForeignKeyConstraint(
            ["participant_id", "incident_id"],
            ["participants.id", "participants.incident_id"],
            ondelete="CASCADE",
        ),
        CheckConstraint(
            f"({_in(CANDIDATE_STATUSES)}) = "
            "(candidate_person_id IS NOT NULL AND score IS NOT NULL)",
            name="candidate_iff_presented",
        ),
        # No candidate is stored for ambiguous (BE-FR-41), so a score
        # without one has nothing to belong to.
        CheckConstraint(
            "candidate_person_id IS NOT NULL OR score IS NULL",
            name="score_with_candidate",
        ),
        CheckConstraint(
            f"({_in(COMPARED_STATUSES)}) = (model_version IS NOT NULL)",
            name="model_version_iff_compared",
        ),
        CheckConstraint(
            "model_version IS NULL OR length(btrim(model_version)) > 0",
            name="model_version_not_blank",
        ),
        CheckConstraint(
            f"({_in(DECIDED_STATUSES)}) = "
            "(decided_by IS NOT NULL AND decided_at IS NOT NULL)",
            name="decision_iff_decided",
        ),
        CheckConstraint(
            "(decided_by IS NULL) = (decided_at IS NULL)",
            name="decision_fields_together",
        ),
        CheckConstraint(
            f"(status = '{IdentificationStatus.AMBIGUOUS.value}') = "
            "(close_matches IS NOT NULL)",
            name="close_matches_iff_ambiguous",
        ),
        # R3 always involves at least the top two records.
        CheckConstraint("close_matches >= 2", name="close_matches_at_least_2"),
        # Cosine similarity of unit vectors.
        CheckConstraint("score >= -1 AND score <= 1", name="score_in_range"),
        CheckConstraint(
            f"next_attempt_at IS NULL OR {_in(SEARCHABLE_STATUSES)}",
            name="attempt_only_while_searchable",
        ),
        CheckConstraint("attempts >= 0", name="attempts_not_negative"),
        # The worker polls "next_attempt_at <= now()" (SKIP LOCKED).
        Index(
            "ix_identifications_due",
            "next_attempt_at",
            postgresql_where=text("next_attempt_at IS NOT NULL"),
        ),
    )

    # For the incident card; the composite key above covers the link.
    incident_id: Mapped[uuid.UUID] = mapped_column(index=True)
    # One identification per participant (§12.2, proposed).
    participant_id: Mapped[uuid.UUID] = mapped_column(unique=True)
    status: Mapped[IdentificationStatus] = mapped_column(
        server_default=IdentificationStatus.PENDING.value
    )
    # ТЗ §10.1 candidate_id. Kept after a rejection; a removed person stays
    # a tombstone row, so the link never dangles.
    candidate_person_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("persons.id"), index=True
    )
    # Similarity reported by pgvector (1 - cosine distance). Not an accuracy
    # figure and never shown as one (§11.4).
    score: Mapped[float | None]
    # Ambiguous only: how many records were too close to tell apart. Shown
    # without names or ranking (R3).
    close_matches: Mapped[int | None]
    # The Face DB model version the comparison ran with.
    model_version: Mapped[str | None]
    # Head of Security's decision (§11.5). SRS names them confirmed_by and
    # confirmed_at; a rejection (proposed) needs the same two fields.
    decided_by: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("users.id"))
    decided_at: Mapped[datetime | None]
    # Search attempts so far; a Face DB outage is retried (§11.7).
    attempts: Mapped[int] = mapped_column(server_default=text("0"))
    # When the worker should run the search; None once it may not run again.
    next_attempt_at: Mapped[datetime | None]


class FaceMessageHold(IdMixin, Base):
    """A face message that arrived before its event (ML contract).

    ML sends it 1-3 s after the event, but the two travel separately, so the
    event may still be on its way. The message waits here for a short
    grace period and is deleted when its event is accepted or the period
    ends, whichever comes first. Never returned by the API.
    """

    __tablename__ = "face_message_holds"
    __table_args__ = (
        # One message per (event, track), as ML sends; a redelivery finds it.
        UniqueConstraint("event_id", "track_id"),
        CheckConstraint("track_id >= 0", name="track_id_not_negative"),
        # A vector only with a usable face, and never without its version.
        CheckConstraint(
            f"(snapshot_quality = '{SnapshotQuality.OK.value}') = "
            "(embedding IS NOT NULL)",
            name="embedding_iff_usable",
        ),
        CheckConstraint(
            "(embedding IS NULL) = (embedding_model_version IS NULL)",
            name="embedding_with_model_version",
        ),
        CheckConstraint(
            "length(btrim(embedding_model_version)) > 0",
            name="model_version_not_blank",
        ),
        CheckConstraint(_UNIT_LENGTH, name="embedding_unit_length"),
        CheckConstraint(_QUALITY_SCORE, name="quality_score_in_range"),
        CheckConstraint("expires_at > received_at", name="expires_after_received"),
    )

    event_id: Mapped[uuid.UUID]
    track_id: Mapped[int] = mapped_column(BigInteger)
    # The camera of the topic; deleted with it.
    camera_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("cameras.id", ondelete="CASCADE"), index=True
    )
    snapshot_quality: Mapped[SnapshotQuality]
    quality_score: Mapped[float | None]
    # Storage key of the face crop, not a URL.
    snapshot_ref: Mapped[str | None]
    embedding: Mapped[list[float] | None] = mapped_column(Vector(EMBEDDING_DIM))
    embedding_model_version: Mapped[str | None]
    received_at: Mapped[datetime]
    # The sweep deletes held messages past this time.
    expires_at: Mapped[datetime] = mapped_column(index=True)
