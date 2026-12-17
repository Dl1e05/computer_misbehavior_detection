"""Identification of incident participants (SRS §11).

Here: a face from ML becomes the participant's vector and a pending
identification, which the timer worker then searches. A face message whose
event has not arrived yet waits in face_message_holds and is attached when
the event is accepted, in the event's transaction.

Callers own the transaction: these functions only flush.
"""

import logging
import uuid
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    FaceMessageHold,
    Identification,
    Incident,
    Participant,
    ParticipantEmbedding,
)
from app.domain.identification import IDENTIFIABLE_INCIDENT_STATUSES
from app.mqtt.faces import FaceMessage
from app.services.realtime import announce_identification

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class FaceData:
    """What a face message says about one participant, wherever it waited."""

    track_id: int
    snapshot_ref: str | None
    quality_score: float | None
    # (vector, model version); None if ML found no usable face.
    vector: tuple[list[float], str] | None

    @classmethod
    def from_message(cls, message: FaceMessage) -> "FaceData":
        return cls(
            track_id=message.track_id,
            snapshot_ref=message.snapshot_ref,
            quality_score=message.quality_score,
            vector=message.vector(),
        )

    @classmethod
    def from_hold(cls, hold: FaceMessageHold) -> "FaceData":
        vector = None
        if hold.embedding is not None and hold.embedding_model_version is not None:
            vector = (list(hold.embedding), hold.embedding_model_version)
        return cls(
            track_id=hold.track_id,
            snapshot_ref=hold.snapshot_ref,
            quality_score=hold.quality_score,
            vector=vector,
        )


class Attach(StrEnum):
    ATTACHED = "attached"
    # The participant already has a face: the first one is kept.
    DUPLICATE = "duplicate"
    # The face message names another camera than the event's.
    OTHER_CAMERA = "other_camera"
    # No such track in the event's incident (P3).
    NOT_A_PARTICIPANT = "not_a_participant"
    # The incident may not be searched (P1, P2).
    NOT_ALLOWED = "not_allowed"


async def attach_face(
    session: AsyncSession,
    face: FaceData,
    *,
    incident: Incident,
    run_id: str,
    camera_id: uuid.UUID,
    received_at: datetime,
) -> Attach:
    """Gives a participant of the incident its face and a pending search.

    A face with no usable vector still gets an identification: the search
    then ends as no_usable_face (R4), so the card can say so.
    """
    if incident.camera_id != camera_id:
        return Attach.OTHER_CAMERA
    participant = await session.scalar(
        select(Participant).where(
            Participant.incident_id == incident.id,
            Participant.run_id == run_id,
            Participant.track_id == face.track_id,
        )
    )
    if participant is None:
        return Attach.NOT_A_PARTICIPANT
    if incident.status not in IDENTIFIABLE_INCIDENT_STATUSES:
        # Nothing is kept: no face is stored for a suspicion (R-ID-1).
        return Attach.NOT_ALLOWED
    if await session.scalar(
        select(Identification.id).where(Identification.participant_id == participant.id)
    ):
        # ML sends one face per event and track, but a track seen again in
        # a repeat event, or a fight's suspicion and confirmation, sends one
        # each time.
        return Attach.DUPLICATE

    # Only face messages set it: events never carry face data (V14).
    if face.snapshot_ref is not None:
        participant.snapshot_ref = face.snapshot_ref
    if face.vector is not None:
        vector, model_version = face.vector
        session.add(
            ParticipantEmbedding(
                participant_id=participant.id,
                embedding=vector,
                embedding_model_version=model_version,
                quality_score=face.quality_score,
            )
        )
    identification = Identification(
        incident_id=incident.id,
        participant_id=participant.id,
        # Due at once: the timer worker searches on its next tick.
        next_attempt_at=received_at,
    )
    session.add(identification)
    # The card can show "search in progress".
    await announce_identification(session, identification)
    return Attach.ATTACHED


async def hold_face(
    session: AsyncSession,
    message: FaceMessage,
    *,
    camera_id: uuid.UUID,
    received_at: datetime,
    expires_at: datetime,
) -> None:
    """Keeps a face message until its event comes; a redelivery is ignored."""
    vector = message.vector()
    session.add(
        FaceMessageHold(
            event_id=message.event_id,
            track_id=message.track_id,
            camera_id=camera_id,
            snapshot_quality=message.snapshot_quality,
            quality_score=message.quality_score,
            snapshot_ref=message.snapshot_ref,
            embedding=vector[0] if vector is not None else None,
            embedding_model_version=vector[1] if vector is not None else None,
            received_at=received_at,
            expires_at=expires_at,
        )
    )
    await session.flush()


async def is_held(session: AsyncSession, event_id: uuid.UUID, track_id: int) -> bool:
    return (
        await session.scalar(
            select(FaceMessageHold.id).where(
                FaceMessageHold.event_id == event_id,
                FaceMessageHold.track_id == track_id,
            )
        )
        is not None
    )


async def release_held_faces(
    session: AsyncSession,
    *,
    event_id: uuid.UUID,
    incident: Incident,
    run_id: str,
    received_at: datetime,
) -> int:
    """Attaches the face messages that came before this event; returns how many.

    Held messages are deleted either way: one that does not fit the event
    has no other event to wait for.
    """
    holds = (
        await session.scalars(
            select(FaceMessageHold)
            .where(FaceMessageHold.event_id == event_id)
            .order_by(FaceMessageHold.track_id)
        )
    ).all()
    attached = 0
    for hold in holds:
        result = await attach_face(
            session,
            FaceData.from_hold(hold),
            incident=incident,
            run_id=run_id,
            camera_id=hold.camera_id,
            received_at=received_at,
        )
        if result is Attach.ATTACHED:
            attached += 1
        elif result is not Attach.DUPLICATE:
            logger.warning(
                "held face message dropped (%s): event=%s track=%s",
                result.value,
                event_id,
                hold.track_id,
            )
    if holds:
        await session.execute(
            delete(FaceMessageHold).where(FaceMessageHold.event_id == event_id)
        )
    return attached


async def drop_expired_holds(session: AsyncSession, *, now: datetime) -> int:
    """Deletes held face messages whose event never came; returns how many."""
    dropped = await session.execute(
        delete(FaceMessageHold)
        .where(FaceMessageHold.expires_at <= now)
        .returning(FaceMessageHold.id)
    )
    return len(dropped.all())
