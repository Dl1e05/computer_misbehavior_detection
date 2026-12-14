"""Face message intake: one MQTT message in, one outcome out (ML contract).

Like event intake: the caller owns the transaction and acknowledges only
after the commit. Every path ends in one of: the face attached to its
participant, the message held for its event, nothing new (a copy), or a
dead letter without the face data.
"""

import hashlib
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, DeadLetter, Incident, ProcessedEvent
from app.domain.event import FailureCode
from app.mqtt.events import Rejection
from app.mqtt.faces import parse_face_message
from app.services.identification import (
    Attach,
    FaceData,
    attach_face,
    hold_face,
    is_held,
)
from app.services.ingest import load_object, storable_payload

logger = logging.getLogger(__name__)

# videoanalytics/v1/cameras/{camera_id}/participants (ML contract).
_FACE_TOPIC = re.compile(r"videoanalytics/v1/cameras/([^/]+)/participants")


def is_face_topic(topic: str) -> bool:
    return _FACE_TOPIC.fullmatch(topic) is not None


class FaceStatus(StrEnum):
    ATTACHED = "attached"
    # Its event has not come yet.
    HELD = "held"
    DUPLICATE = "duplicate"
    REJECTED = "rejected"


@dataclass(frozen=True)
class FaceOutcome:
    status: FaceStatus
    # Set for REJECTED only.
    code: FailureCode | None = None


_REJECTIONS: dict[Attach, Rejection] = {
    Attach.OTHER_CAMERA: Rejection(
        FailureCode.UNKNOWN_CAMERA, "camera_id: not the camera of the event"
    ),
    Attach.NOT_A_PARTICIPANT: Rejection(
        FailureCode.INVALID_PARTICIPANTS, "track_id: not a participant of the event"
    ),
    Attach.NOT_ALLOWED: Rejection(
        FailureCode.IDENTIFICATION_NOT_ALLOWED,
        "event_id: the incident may not be searched",
    ),
}


async def ingest_face_message(
    session: AsyncSession,
    raw: bytes,
    *,
    topic: str,
    received_at: datetime,
    hold_for: timedelta,
) -> FaceOutcome:
    payload_hash = hashlib.sha256(raw).hexdigest()

    async def reject(rejection: Rejection) -> FaceOutcome:
        return await _reject(
            session,
            raw,
            rejection,
            topic=topic,
            received_at=received_at,
            payload_hash=payload_hash,
        )

    parsed = parse_face_message(raw)
    if isinstance(parsed, Rejection):
        return await reject(parsed)
    message = parsed

    match = _FACE_TOPIC.fullmatch(topic)
    if match is None or match.group(1) != message.camera_id:
        return await reject(
            Rejection(FailureCode.UNKNOWN_CAMERA, "camera_id: does not match the topic")
        )
    camera = await session.scalar(
        select(Camera).where(Camera.code == message.camera_id)
    )
    if camera is None:
        return await reject(
            Rejection(FailureCode.UNKNOWN_CAMERA, "camera_id: unknown or disabled")
        )

    stored = await session.get(ProcessedEvent, message.event_id)
    if stored is None:
        if not camera.enabled:
            return await reject(
                Rejection(FailureCode.UNKNOWN_CAMERA, "camera_id: unknown or disabled")
            )
        # Sent 1-3 s after its event, but on another topic: the event may
        # still be on its way, or may have been rejected.
        if await is_held(session, message.event_id, message.track_id):
            return FaceOutcome(FaceStatus.DUPLICATE)
        await hold_face(
            session,
            message,
            camera_id=camera.id,
            received_at=received_at,
            expires_at=received_at + hold_for,
        )
        return FaceOutcome(FaceStatus.HELD)

    # The event was accepted: its face is attached even if the camera has
    # been disabled since, as a redelivered event is still a duplicate.
    incident = await session.get_one(Incident, uuid.UUID(stored.result["incident_id"]))
    result = await attach_face(
        session,
        FaceData.from_message(message),
        incident=incident,
        run_id=stored.result["run_id"],
        camera_id=camera.id,
        received_at=received_at,
    )
    if result is Attach.ATTACHED:
        return FaceOutcome(FaceStatus.ATTACHED)
    if result is Attach.DUPLICATE:
        return FaceOutcome(FaceStatus.DUPLICATE)
    return await reject(_REJECTIONS[result])


async def _reject(
    session: AsyncSession,
    raw: bytes,
    rejection: Rejection,
    *,
    topic: str,
    received_at: datetime,
    payload_hash: str,
) -> FaceOutcome:
    # Face data is expected on this topic, so it is no privacy violation;
    # storable_payload removes it before the dead letter is saved.
    session.add(
        DeadLetter(
            received_at=received_at,
            topic=topic,
            failure_code=rejection.code.value,
            payload_hash=payload_hash,
            raw_payload=storable_payload(load_object(raw)),
        )
    )
    await session.flush()
    logger.warning(
        "face message rejected: %s (%s) topic=%s hash=%s",
        rejection.code.value,
        rejection.detail,
        topic,
        payload_hash,
    )
    return FaceOutcome(FaceStatus.REJECTED, code=rejection.code)
