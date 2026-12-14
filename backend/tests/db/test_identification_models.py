"""The identification tables (SRS §11.3, §11.5, §12.2)."""

import math
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    FaceMessageHold,
    Identification,
    Incident,
    Participant,
    ParticipantEmbedding,
    Person,
    User,
)
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import IdentificationStatus, SnapshotQuality
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity

RECEIVED = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)


def unit(first: float = 1.0) -> list[float]:
    """A vector of length 1, pointing mostly along the first axis."""
    rest = math.sqrt(max(0.0, 1 - first * first) / (EMBEDDING_DIM - 1))
    return [first] + [rest] * (EMBEDDING_DIM - 1)


async def add_participant(
    session: AsyncSession, incident_id: uuid.UUID, track_id: int = 7
) -> Participant:
    participant = Participant(
        incident_id=incident_id,
        run_id="run-1",
        track_id=track_id,
        confidence=0.9,
        model_version="det-1",
    )
    session.add(participant)
    await session.flush()
    return participant


@pytest.fixture
async def participant(db_session: AsyncSession, incident_id: uuid.UUID) -> Participant:
    return await add_participant(db_session, incident_id)


@pytest.fixture
async def hos(db_session: AsyncSession) -> User:
    user = User(login="hos-ident", password_hash="x", role=Role.HEAD_OF_SECURITY)
    db_session.add(user)
    await db_session.flush()
    return user


@pytest.fixture
async def person(db_session: AsyncSession, hos: User) -> Person:
    # Searchability does not matter here; only the link to a person row.
    person = Person(display_label="Ivan P.", created_by=hos.id)
    db_session.add(person)
    await db_session.flush()
    return person


@pytest.fixture
async def identification(
    db_session: AsyncSession, participant: Participant
) -> Identification:
    row = Identification(
        incident_id=participant.incident_id, participant_id=participant.id
    )
    db_session.add(row)
    await db_session.flush()
    return row


# Participant vectors


async def test_participant_vector_is_stored(
    db_session: AsyncSession, participant: Participant
) -> None:
    row = ParticipantEmbedding(
        participant_id=participant.id,
        embedding=unit(0.6),
        embedding_model_version="insightface-buffalo_l-1.0",
        quality_score=0.8,
    )
    db_session.add(row)
    await db_session.flush()
    row_id = row.id
    db_session.expire_all()

    stored = await db_session.get_one(ParticipantEmbedding, row_id)
    assert len(stored.embedding) == EMBEDDING_DIM
    assert stored.embedding[0] == pytest.approx(0.6)
    assert stored.created_at is not None


async def test_one_vector_per_participant(
    db_session: AsyncSession, participant: Participant
) -> None:
    db_session.add(
        ParticipantEmbedding(
            participant_id=participant.id, embedding=unit(), embedding_model_version="m"
        )
    )
    await db_session.flush()

    with pytest.raises(IntegrityError, match="uq_participant_embeddings"):
        async with db_session.begin_nested():
            db_session.add(
                ParticipantEmbedding(
                    participant_id=participant.id,
                    embedding=unit(0.5),
                    embedding_model_version="m",
                )
            )
            await db_session.flush()


@pytest.mark.parametrize(
    ("embedding", "model_version", "quality_score", "error"),
    [
        pytest.param(unit()[:-1], "m", None, "dimensions", id="511"),
        pytest.param([0.5] + [0.0] * 511, "m", None, "unit_length", id="short"),
        pytest.param([1.02] + [0.0] * 511, "m", None, "unit_length", id="long"),
        pytest.param(unit(), " ", None, "model_version_not_blank", id="no-version"),
        pytest.param(unit(), "m", 1.5, "quality_score_in_range", id="quality>1"),
        pytest.param(unit(), "m", -0.1, "quality_score_in_range", id="quality<0"),
    ],
)
async def test_participant_vector_rules(
    db_session: AsyncSession,
    participant: Participant,
    embedding: list[float],
    model_version: str,
    quality_score: float | None,
    error: str,
) -> None:
    with pytest.raises(DBAPIError, match=error):
        async with db_session.begin_nested():
            db_session.add(
                ParticipantEmbedding(
                    participant_id=participant.id,
                    embedding=embedding,
                    embedding_model_version=model_version,
                    quality_score=quality_score,
                )
            )
            await db_session.flush()


async def test_vector_within_the_length_tolerance_is_stored(
    db_session: AsyncSession, participant: Participant
) -> None:
    # The ML contract allows 1 ± 0.01.
    db_session.add(
        ParticipantEmbedding(
            participant_id=participant.id,
            embedding=[1.009] + [0.0] * (EMBEDDING_DIM - 1),
            embedding_model_version="m",
        )
    )
    await db_session.flush()


async def test_app_may_delete_but_not_change_a_participant_vector(
    db_session: AsyncSession, participant: Participant
) -> None:
    db_session.add(
        ParticipantEmbedding(
            participant_id=participant.id, embedding=unit(), embedding_model_version="m"
        )
    )
    await db_session.flush()

    with pytest.raises(DBAPIError, match="permission denied"):
        async with db_session.begin_nested():
            await db_session.execute(
                text("UPDATE participant_embeddings SET embedding_model_version = 'x'")
            )
    # Retention removes them (OQ-17).
    await db_session.execute(text("DELETE FROM participant_embeddings"))


# Identifications


async def test_identification_defaults(
    db_session: AsyncSession, identification: Identification
) -> None:
    await db_session.refresh(identification)

    assert identification.status is IdentificationStatus.PENDING
    assert (identification.attempts, identification.version) == (0, 1)
    assert (
        identification.candidate_person_id,
        identification.score,
        identification.close_matches,
        identification.model_version,
        identification.decided_by,
        identification.next_attempt_at,
    ) == (None, None, None, None, None, None)


async def test_identification_names_a_participant_of_its_own_incident(
    db_session: AsyncSession, participant: Participant, camera_id: uuid.UUID
) -> None:
    # P3 in the schema: another incident's participant is refused.
    other = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=RECEIVED,
        created_received_at=RECEIVED,
        model_version="det-1",
    )
    db_session.add(other)
    await db_session.flush()

    with pytest.raises(IntegrityError, match="fk_identifications_participant_id"):
        async with db_session.begin_nested():
            db_session.add(
                Identification(incident_id=other.id, participant_id=participant.id)
            )
            await db_session.flush()


async def test_one_identification_per_participant(
    db_session: AsyncSession, identification: Identification
) -> None:
    with pytest.raises(IntegrityError, match="uq_identifications_participant_id"):
        async with db_session.begin_nested():
            db_session.add(
                Identification(
                    incident_id=identification.incident_id,
                    participant_id=identification.participant_id,
                )
            )
            await db_session.flush()


# Each statement breaks exactly one rule of a pending identification.
# :person and :user are bound by the test.
_COMPARED = "model_version = 'face-1'"
_CANDIDATE = "candidate_person_id = :person, score = 0.7"
_DECIDED = "decided_by = :user, decided_at = now()"


async def update_identification(
    session: AsyncSession, changes: str, person: Person, user: User
) -> None:
    # changes are fixed strings of this module; the ids are bound.
    await session.execute(
        text(f"UPDATE identifications SET {changes}"),  # noqa: S608
        {"person": person.id, "user": user.id},
    )


@pytest.mark.parametrize(
    ("changes", "constraint"),
    [
        (f"status = 'candidate_presented', {_COMPARED}", "candidate_iff_presented"),
        (_CANDIDATE, "candidate_iff_presented"),
        ("score = 0.5", "score_with_candidate"),
        ("status = 'no_match'", "model_version_iff_compared"),
        (_COMPARED, "model_version_iff_compared"),
        ("status = 'no_match', model_version = ' '", "model_version_not_blank"),
        (
            f"status = 'confirmed', {_COMPARED}, {_CANDIDATE}",
            "decision_iff_decided",
        ),
        (_DECIDED, "decision_iff_decided"),
        ("decided_at = now()", "decision_fields_together"),
        (f"status = 'ambiguous', {_COMPARED}", "close_matches_iff_ambiguous"),
        ("close_matches = 2", "close_matches_iff_ambiguous"),
        (
            f"status = 'ambiguous', {_COMPARED}, close_matches = 1",
            "close_matches_at_least_2",
        ),
        (
            f"status = 'candidate_presented', {_COMPARED}, "
            "candidate_person_id = :person, score = 1.5",
            "score_in_range",
        ),
        (
            f"status = 'no_match', {_COMPARED}, next_attempt_at = now()",
            "attempt_only_while_searchable",
        ),
        ("attempts = -1", "attempts_not_negative"),
        ("status = 'maybe'", "identificationstatus"),
    ],
)
async def test_identification_rules(
    db_session: AsyncSession,
    identification: Identification,
    person: Person,
    hos: User,
    changes: str,
    constraint: str,
) -> None:
    with pytest.raises(IntegrityError, match=constraint):
        async with db_session.begin_nested():
            await update_identification(db_session, changes, person, hos)


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param("next_attempt_at = now()", id="pending-due"),
        pytest.param(
            "status = 'database_unavailable', attempts = 1, next_attempt_at = now()",
            id="retry",
        ),
        pytest.param("status = 'database_unavailable', attempts = 3", id="gave-up"),
        pytest.param("status = 'no_usable_face'", id="no-usable-face"),
        pytest.param("status = 'model_version_mismatch'", id="mismatch"),
        pytest.param(f"status = 'no_match', {_COMPARED}", id="no-match"),
        pytest.param(
            f"status = 'ambiguous', {_COMPARED}, close_matches = 3", id="ambiguous"
        ),
        pytest.param(
            f"status = 'candidate_presented', {_COMPARED}, {_CANDIDATE}",
            id="candidate",
        ),
        pytest.param(
            f"status = 'confirmed', {_COMPARED}, {_CANDIDATE}, {_DECIDED}",
            id="confirmed",
        ),
        pytest.param(
            f"status = 'rejected', {_COMPARED}, {_CANDIDATE}, {_DECIDED}",
            id="rejected",
        ),
    ],
)
async def test_identification_states_that_are_allowed(
    db_session: AsyncSession,
    identification: Identification,
    person: Person,
    hos: User,
    changes: str,
) -> None:
    await update_identification(db_session, changes, person, hos)


async def test_app_may_not_delete_an_identification(
    db_session: AsyncSession, identification: Identification
) -> None:
    # HOS decisions stay on record (§11.5).
    with pytest.raises(DBAPIError, match="permission denied"):
        async with db_session.begin_nested():
            await db_session.execute(text("DELETE FROM identifications"))


async def test_identification_goes_with_its_participant(
    db_session: AsyncSession, identification: Identification, participant: Participant
) -> None:
    # The cascade runs with the table owner's rights, so it works although
    # the app itself may not delete identifications.
    db_session.add(
        ParticipantEmbedding(
            participant_id=participant.id, embedding=unit(), embedding_model_version="m"
        )
    )
    await db_session.flush()

    await db_session.execute(
        text("DELETE FROM participants WHERE id = :id"), {"id": participant.id}
    )

    for table in (Identification, ParticipantEmbedding):
        assert await db_session.scalar(select(func.count()).select_from(table)) == 0


# Face messages held for their event


def hold(camera_id: uuid.UUID, **changes: object) -> FaceMessageHold:
    values: dict[str, object] = {
        "event_id": uuid.uuid4(),
        "track_id": 7,
        "camera_id": camera_id,
        "snapshot_quality": SnapshotQuality.OK,
        "quality_score": 0.9,
        "snapshot_ref": "snapshots/cam-01/abc.jpg",
        "embedding": unit(),
        "embedding_model_version": "insightface-buffalo_l-1.0",
        "received_at": RECEIVED,
        "expires_at": RECEIVED + timedelta(seconds=60),
    }
    values.update(changes)
    return FaceMessageHold(**values)


async def test_held_messages_with_and_without_a_face(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    db_session.add_all(
        [
            hold(camera_id),
            hold(
                camera_id,
                snapshot_quality=SnapshotQuality.NO_USABLE_FACE,
                embedding=None,
                embedding_model_version=None,
            ),
        ]
    )
    await db_session.flush()

    # Deleted when the event comes or the grace period ends.
    await db_session.execute(text("DELETE FROM face_message_holds"))


async def test_one_held_message_per_event_and_track(
    db_session: AsyncSession, camera_id: uuid.UUID
) -> None:
    first = hold(camera_id)
    db_session.add(first)
    await db_session.flush()

    with pytest.raises(IntegrityError, match="uq_face_message_holds"):
        async with db_session.begin_nested():
            db_session.add(hold(camera_id, event_id=first.event_id))
            await db_session.flush()


@pytest.mark.parametrize(
    ("changes", "error"),
    [
        pytest.param(
            {"embedding": None, "embedding_model_version": None},
            "embedding_iff_usable",
            id="ok-without-vector",
        ),
        pytest.param(
            {"snapshot_quality": SnapshotQuality.NO_USABLE_FACE},
            "embedding_iff_usable",
            id="vector-without-face",
        ),
        pytest.param(
            {"embedding_model_version": None},
            "embedding_with_model_version",
            id="vector-without-version",
        ),
        pytest.param(
            {"embedding_model_version": "  "},
            "model_version_not_blank",
            id="blank-version",
        ),
        pytest.param({"embedding": [0.5] + [0.0] * 511}, "unit_length", id="not-unit"),
        pytest.param({"quality_score": 2.0}, "quality_score_in_range", id="quality"),
        pytest.param({"track_id": -1}, "track_id_not_negative", id="track"),
        pytest.param({"expires_at": RECEIVED}, "expires_after_received", id="expires"),
    ],
)
async def test_held_message_rules(
    db_session: AsyncSession,
    camera_id: uuid.UUID,
    changes: dict[str, object],
    error: str,
) -> None:
    with pytest.raises(IntegrityError, match=error):
        async with db_session.begin_nested():
            db_session.add(hold(camera_id, **changes))
            await db_session.flush()
