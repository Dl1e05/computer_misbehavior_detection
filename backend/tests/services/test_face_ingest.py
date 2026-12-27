"""Face messages: attached to their participant, or held for their event."""

import json
import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    Camera,
    DeadLetter,
    FaceMessageHold,
    Identification,
    Incident,
    Notification,
    Participant,
    ParticipantEmbedding,
)
from app.domain.event import FailureCode
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import IdentificationStatus
from app.domain.incident import IncidentStatus, Role
from app.domain.notification import NotificationKind
from app.mqtt.events import EventLimits
from app.services.face_ingest import (
    FaceOutcome,
    FaceStatus,
    ingest_face_message,
    is_face_topic,
)
from app.services.identification import drop_expired_holds
from app.services.incidents import IncidentTimings
from app.services.ingest import IngestStatus, ingest_event

RECEIVED_AT = datetime(2026, 10, 25, 9, 14, 4, tzinfo=UTC)
FACE_AT = RECEIVED_AT + timedelta(seconds=2)
HOLD_FOR = timedelta(seconds=60)
TIMINGS = IncidentTimings(
    suspicion=timedelta(seconds=10),
    escalation=timedelta(seconds=30),
    clip_pre_roll=timedelta(seconds=5),
    clip_post_roll=timedelta(seconds=5),
    clock_skew_warn=timedelta(seconds=2),
    repeat_window=timedelta(seconds=60),
)
EVENT_TOPIC = "videoanalytics/v1/cameras/cam-01/events"
FACE_TOPIC = "videoanalytics/v1/cameras/cam-01/participants"
MODEL = "insightface-buffalo_l-1.0"
# 512 of these make a unit vector; never in logs or dead letters.
VALUE = 1 / math.sqrt(EMBEDDING_DIM)

MakeCamera = Callable[[str], Awaitable[Camera]]


def event(**changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "event_id": str(uuid.uuid4()),
        "event_type": "detection",
        "camera_id": "cam-01",
        "occurred_at": "2026-10-25T09:14:03.217Z",
        "incident_type": "fall",
        "run_id": "run-1",
        "model_version": "fall-1.0",
        "participants": [{"track_id": 17, "confidence": 0.91}],
    } | changes


def face(event_id: str, **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "event_id": event_id,
        "camera_id": "cam-01",
        "track_id": 17,
        "snapshot_ref": "snapshots/cam-01/17.jpg",
        "snapshot_quality": "ok",
        "quality_score": 0.82,
        "embedding": [VALUE] * EMBEDDING_DIM,
        "embedding_model_version": MODEL,
    } | changes


NO_FACE = {
    "snapshot_quality": "no_usable_face",
    "embedding": None,
    "embedding_model_version": None,
}


async def send_event(
    session: AsyncSession, payload: dict[str, Any], at: datetime = RECEIVED_AT
) -> None:
    outcome = await ingest_event(
        session,
        json.dumps(payload).encode(),
        topic=EVENT_TOPIC,
        limits=EventLimits(received_at=at, max_future=timedelta(seconds=60)),
        timings=TIMINGS,
    )
    assert outcome.status is IngestStatus.ACCEPTED, outcome


async def send_face(
    session: AsyncSession,
    payload: dict[str, Any] | bytes,
    *,
    topic: str = FACE_TOPIC,
    at: datetime = FACE_AT,
) -> FaceOutcome:
    raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    return await ingest_face_message(
        session, raw, topic=topic, received_at=at, hold_for=HOLD_FOR
    )


async def count(session: AsyncSession, model: type[Any]) -> int:
    return await session.scalar(select(func.count()).select_from(model)) or 0


async def nothing_kept(session: AsyncSession) -> bool:
    counts = [
        await count(session, model)
        for model in (ParticipantEmbedding, Identification, FaceMessageHold)
    ]
    return counts == [0, 0, 0]


def rejected(code: FailureCode) -> FaceOutcome:
    return FaceOutcome(FaceStatus.REJECTED, code=code)


def test_face_topic() -> None:
    assert is_face_topic(FACE_TOPIC)
    assert not is_face_topic(EVENT_TOPIC)
    assert not is_face_topic("videoanalytics/v1/cameras/a/b/participants")


# After the event


@pytest.mark.usefixtures("camera_id")
async def test_face_after_its_event_is_attached(db_session: AsyncSession) -> None:
    payload = event()
    await send_event(db_session, payload)

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.ATTACHED)
    participant = (await db_session.scalars(select(Participant))).one()
    assert participant.snapshot_ref == "snapshots/cam-01/17.jpg"
    stored = (await db_session.scalars(select(ParticipantEmbedding))).one()
    assert stored.participant_id == participant.id
    assert stored.embedding_model_version == MODEL
    assert stored.quality_score == pytest.approx(0.82)
    assert stored.embedding[0] == pytest.approx(VALUE)
    identification = (await db_session.scalars(select(Identification))).one()
    assert (
        identification.incident_id,
        identification.participant_id,
        identification.status,
        identification.next_attempt_at,
    ) == (
        participant.incident_id,
        participant.id,
        IdentificationStatus.PENDING,
        FACE_AT,
    )
    # The card can show the search as started.
    signals = await db_session.execute(
        select(Notification.target_role, Notification.incident_id)
        .where(Notification.kind == NotificationKind.IDENTIFICATION_UPDATE)
        .order_by(Notification.target_role)
    )
    assert [tuple(row) for row in signals] == [
        (Role.HEAD_OF_SECURITY, participant.incident_id),
        (Role.OPERATOR, participant.incident_id),
    ]


@pytest.mark.usefixtures("camera_id")
async def test_face_of_whoever_took_a_thing_is_searched(
    db_session: AsyncSession,
) -> None:
    # The face is what the operator checks a taken thing by.
    payload = event(
        schema_version="1.1", incident_type="object_taken", bbox=[0.4, 0.5, 0.5, 0.6]
    )
    await send_event(db_session, payload)

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.ATTACHED)
    identification = (await db_session.scalars(select(Identification))).one()
    assert identification.status is IdentificationStatus.PENDING


@pytest.mark.usefixtures("camera_id")
async def test_no_usable_face_gets_an_identification_without_a_vector(
    db_session: AsyncSession,
) -> None:
    # The search then ends as no_usable_face (R4).
    payload = event()
    await send_event(db_session, payload)

    outcome = await send_face(
        db_session, face(payload["event_id"], **NO_FACE, snapshot_ref=None)
    )

    assert outcome == FaceOutcome(FaceStatus.ATTACHED)
    assert await count(db_session, ParticipantEmbedding) == 0
    assert await count(db_session, Identification) == 1
    participant = (await db_session.scalars(select(Participant))).one()
    assert participant.snapshot_ref is None


@pytest.mark.usefixtures("camera_id")
async def test_redelivered_face_changes_nothing(db_session: AsyncSession) -> None:
    payload = event()
    await send_event(db_session, payload)
    await send_face(db_session, face(payload["event_id"]))

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.DUPLICATE)
    assert await count(db_session, ParticipantEmbedding) == 1
    assert await count(db_session, Identification) == 1


@pytest.mark.usefixtures("camera_id")
async def test_a_track_seen_again_keeps_its_first_face(
    db_session: AsyncSession,
) -> None:
    # A repeat event for the same person sends another face message.
    first, repeat = event(), event()
    await send_event(db_session, first)
    await send_event(db_session, repeat, at=RECEIVED_AT + timedelta(seconds=5))
    await send_face(db_session, face(first["event_id"]))

    outcome = await send_face(
        db_session, face(repeat["event_id"], snapshot_ref="snapshots/other.jpg")
    )

    assert outcome == FaceOutcome(FaceStatus.DUPLICATE)
    participant = (await db_session.scalars(select(Participant))).one()
    assert participant.snapshot_ref == "snapshots/cam-01/17.jpg"
    assert await count(db_session, ParticipantEmbedding) == 1


@pytest.mark.usefixtures("camera_id")
async def test_each_participant_gets_its_own_identification(
    db_session: AsyncSession,
) -> None:
    payload = event(
        participants=[
            {"track_id": 17, "confidence": 0.9},
            {"track_id": 18, "confidence": 0.8},
        ]
    )
    await send_event(db_session, payload)

    for track_id in (17, 18):
        outcome = await send_face(
            db_session, face(payload["event_id"], track_id=track_id)
        )
        assert outcome == FaceOutcome(FaceStatus.ATTACHED)

    assert await count(db_session, Identification) == 2


# Which incidents may be searched (P1, P2)


def fight(stage: str, **changes: Any) -> dict[str, Any]:
    return event(
        event_type=stage, incident_type="fight", episode_id="episode-1", **changes
    )


@pytest.mark.usefixtures("camera_id")
async def test_face_of_a_suspicion_is_refused(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    # R-ID-1: no search, and no face kept, before the system confirms.
    payload = fight("suspicion")
    await send_event(db_session, payload)

    with caplog.at_level(logging.DEBUG):
        outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == rejected(FailureCode.IDENTIFICATION_NOT_ALLOWED)
    assert await nothing_kept(db_session)
    participant = (await db_session.scalars(select(Participant))).one()
    assert participant.snapshot_ref is None
    letter = (await db_session.scalars(select(DeadLetter))).one()
    assert letter.failure_code == "IDENTIFICATION_NOT_ALLOWED"
    assert letter.raw_payload is not None
    assert not {"embedding", "embedding_model_version", "snapshot_ref"} & set(
        letter.raw_payload
    )
    assert str(VALUE)[:8] not in caplog.text


@pytest.mark.usefixtures("camera_id")
async def test_face_of_a_confirmed_fight_is_attached(
    db_session: AsyncSession,
) -> None:
    suspicion, confirmation = fight("suspicion"), fight("confirmation")
    await send_event(db_session, suspicion)
    await send_event(db_session, confirmation, at=RECEIVED_AT + timedelta(seconds=3))

    # Even the suspicion's face, once the incident is confirmed.
    for payload in (suspicion, confirmation):
        await send_face(db_session, face(payload["event_id"]))

    assert await count(db_session, Identification) == 1


@pytest.mark.parametrize(
    "status",
    [IncidentStatus.FALSE_ALARM, IncidentStatus.NOT_CONFIRMED],
)
@pytest.mark.usefixtures("camera_id")
async def test_face_of_a_dismissed_incident_is_refused(
    db_session: AsyncSession, status: IncidentStatus
) -> None:
    payload = event()
    await send_event(db_session, payload)
    # A shortcut: NOT_CONFIRMED is really a fight's, which never rang.
    rang = {} if status is IncidentStatus.FALSE_ALARM else {"alarm_received_at": None}
    await db_session.execute(update(Incident).values(status=status, **rang))

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == rejected(FailureCode.IDENTIFICATION_NOT_ALLOWED)
    assert await nothing_kept(db_session)


@pytest.mark.parametrize(
    "status",
    [IncidentStatus.IN_PROGRESS, IncidentStatus.CONFIRMED],
)
@pytest.mark.usefixtures("camera_id")
async def test_face_of_an_incident_in_work_is_attached(
    db_session: AsyncSession, status: IncidentStatus
) -> None:
    payload = event()
    await send_event(db_session, payload)
    await db_session.execute(update(Incident).values(status=status))

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.ATTACHED)


# Rejected


@pytest.mark.usefixtures("camera_id")
async def test_track_not_in_the_event_is_refused(db_session: AsyncSession) -> None:
    # P3: only participants of the incident are searched.
    payload = event()
    await send_event(db_session, payload)

    outcome = await send_face(db_session, face(payload["event_id"], track_id=99))

    assert outcome == rejected(FailureCode.INVALID_PARTICIPANTS)
    assert await nothing_kept(db_session)


@pytest.mark.usefixtures("camera_id")
async def test_face_from_another_camera_than_its_event_is_refused(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-02")
    payload = event()
    await send_event(db_session, payload)

    outcome = await send_face(
        db_session,
        face(payload["event_id"], camera_id="cam-02"),
        topic="videoanalytics/v1/cameras/cam-02/participants",
    )

    assert outcome == rejected(FailureCode.UNKNOWN_CAMERA)
    assert await nothing_kept(db_session)


@pytest.mark.usefixtures("camera_id")
async def test_camera_must_match_the_topic(db_session: AsyncSession) -> None:
    outcome = await send_face(
        db_session,
        face(str(uuid.uuid4())),
        topic="videoanalytics/v1/cameras/cam-02/participants",
    )

    assert outcome == rejected(FailureCode.UNKNOWN_CAMERA)
    assert await nothing_kept(db_session)


async def test_unknown_camera_is_refused(db_session: AsyncSession) -> None:
    outcome = await send_face(db_session, face(str(uuid.uuid4())))

    assert outcome == rejected(FailureCode.UNKNOWN_CAMERA)
    assert await nothing_kept(db_session)


async def test_disabled_camera_is_refused(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.enabled = False
    await db_session.flush()

    outcome = await send_face(db_session, face(str(uuid.uuid4())))

    assert outcome == rejected(FailureCode.UNKNOWN_CAMERA)


async def test_face_of_an_accepted_event_is_attached_after_the_camera_is_disabled(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # Like a redelivered event: accepted is accepted (§7.2).
    camera = await make_camera("cam-01")
    payload = event()
    await send_event(db_session, payload)
    camera.enabled = False
    await db_session.flush()

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.ATTACHED)
    assert await count(db_session, Identification) == 1


@pytest.mark.usefixtures("camera_id")
async def test_invalid_message_leaves_a_dead_letter_without_face_data(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        outcome = await send_face(
            db_session, face(str(uuid.uuid4()), embedding=[VALUE] * 100)
        )

    assert outcome == rejected(FailureCode.INVALID_EMBEDDING)
    letter = (await db_session.scalars(select(DeadLetter))).one()
    assert (letter.topic, letter.received_at) == (FACE_TOPIC, FACE_AT)
    assert letter.raw_payload is not None
    assert letter.raw_payload["track_id"] == 17
    assert "embedding" not in letter.raw_payload
    assert str(VALUE)[:8] not in caplog.text
    assert await nothing_kept(db_session)


async def test_malformed_message_keeps_only_its_hash(db_session: AsyncSession) -> None:
    outcome = await send_face(db_session, b"not json")

    assert outcome == rejected(FailureCode.MALFORMED_JSON)
    letter = (await db_session.scalars(select(DeadLetter))).one()
    assert letter.raw_payload is None


# Before the event


@pytest.mark.usefixtures("camera_id")
async def test_face_before_its_event_is_held(db_session: AsyncSession) -> None:
    payload = event()

    outcome = await send_face(db_session, face(payload["event_id"]), at=RECEIVED_AT)

    assert outcome == FaceOutcome(FaceStatus.HELD)
    hold = (await db_session.scalars(select(FaceMessageHold))).one()
    assert (str(hold.event_id), hold.track_id, hold.snapshot_ref) == (
        payload["event_id"],
        17,
        "snapshots/cam-01/17.jpg",
    )
    assert (hold.received_at, hold.expires_at) == (RECEIVED_AT, RECEIVED_AT + HOLD_FOR)
    assert hold.embedding is not None
    assert hold.embedding_model_version == MODEL


@pytest.mark.usefixtures("camera_id")
async def test_held_face_is_attached_when_its_event_comes(
    db_session: AsyncSession,
) -> None:
    payload = event()
    await send_face(db_session, face(payload["event_id"]), at=RECEIVED_AT)

    await send_event(db_session, payload, at=FACE_AT)

    assert await count(db_session, FaceMessageHold) == 0
    stored = (await db_session.scalars(select(ParticipantEmbedding))).one()
    assert stored.embedding_model_version == MODEL
    assert stored.quality_score == pytest.approx(0.82)
    assert stored.embedding[0] == pytest.approx(VALUE)
    identification = (await db_session.scalars(select(Identification))).one()
    # Due from the event's arrival, when the search may start.
    assert identification.next_attempt_at == FACE_AT
    participant = (await db_session.scalars(select(Participant))).one()
    assert participant.snapshot_ref == "snapshots/cam-01/17.jpg"


@pytest.mark.usefixtures("camera_id")
async def test_held_no_usable_face_is_attached_too(db_session: AsyncSession) -> None:
    payload = event()
    await send_face(db_session, face(payload["event_id"], **NO_FACE), at=RECEIVED_AT)

    await send_event(db_session, payload, at=FACE_AT)

    assert await count(db_session, ParticipantEmbedding) == 0
    assert await count(db_session, Identification) == 1
    assert await count(db_session, FaceMessageHold) == 0


@pytest.mark.usefixtures("camera_id")
async def test_redelivered_held_face_is_held_once(db_session: AsyncSession) -> None:
    payload = event()
    await send_face(db_session, face(payload["event_id"]), at=RECEIVED_AT)

    outcome = await send_face(db_session, face(payload["event_id"]))

    assert outcome == FaceOutcome(FaceStatus.DUPLICATE)
    assert await count(db_session, FaceMessageHold) == 1


@pytest.mark.usefixtures("camera_id")
async def test_held_faces_that_do_not_fit_are_dropped(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    # A suspicion's face, and a track the event does not have.
    payload = fight("suspicion")
    for track_id in (17, 99):
        await send_face(
            db_session, face(payload["event_id"], track_id=track_id), at=RECEIVED_AT
        )

    with caplog.at_level(logging.WARNING):
        await send_event(db_session, payload, at=FACE_AT)

    assert await nothing_kept(db_session)
    assert "held face message dropped (not_allowed)" in caplog.text
    assert "held face message dropped (not_a_participant)" in caplog.text


@pytest.mark.usefixtures("camera_id")
async def test_held_faces_of_other_events_stay(db_session: AsyncSession) -> None:
    payload, other = event(), event()
    await send_face(db_session, face(other["event_id"]), at=RECEIVED_AT)

    await send_event(db_session, payload, at=FACE_AT)

    assert await count(db_session, FaceMessageHold) == 1
    assert await count(db_session, Identification) == 0


@pytest.mark.usefixtures("camera_id")
async def test_expired_holds_are_dropped(db_session: AsyncSession) -> None:
    early, late = str(uuid.uuid4()), str(uuid.uuid4())
    await send_face(db_session, face(early), at=RECEIVED_AT)
    await send_face(db_session, face(late), at=RECEIVED_AT + timedelta(seconds=30))

    dropped = await drop_expired_holds(db_session, now=RECEIVED_AT + HOLD_FOR)

    assert dropped == 1
    remaining = (await db_session.scalars(select(FaceMessageHold))).one()
    assert str(remaining.event_id) == late
