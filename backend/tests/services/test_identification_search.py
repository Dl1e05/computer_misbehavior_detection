"""The identification search (SRS §11.1-11.4, §11.7, §11.8)."""

import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select, text, update
from sqlalchemy.exc import DBAPIError, OperationalError, ProgrammingError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    AuditEntry,
    Consent,
    FaceEmbedding,
    Identification,
    Incident,
    Notification,
    Participant,
    ParticipantEmbedding,
    Person,
    User,
)
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.face import EMBEDDING_DIM
from app.domain.identification import IdentificationStatus, decide
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind
from app.services import identification_search
from app.services.identification_search import (
    MAX_ATTEMPTS,
    RETRY_AFTER,
    FaceDbHealth,
    SearchRules,
    search_due_identifications,
    top_matches,
)
from app.services.realtime import announce_identification

NOW = datetime(2026, 12, 14, 12, 0, tzinfo=UTC)
MODEL = "insightface-buffalo_l-1.0"
RULES = SearchRules(model_version=MODEL, top_k=5, threshold=0.5, margin=0.125)
QUERY = [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def at(similarity: float, axis: int = 1) -> list[float]:
    """A unit vector with this cosine similarity to QUERY."""
    vector = [0.0] * EMBEDDING_DIM
    vector[0] = similarity
    vector[axis] = math.sqrt(1 - similarity * similarity)
    return vector


@pytest.fixture
async def factory(db_session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    # Joined to the test's transaction; commits only release a savepoint.
    return async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


@pytest.fixture
async def admin(db_session: AsyncSession) -> User:
    user = User(login="adm-search", password_hash="x", role=Role.ADMINISTRATOR)
    db_session.add(user)
    await db_session.flush()
    return user


@pytest.fixture
async def incident(db_session: AsyncSession, camera_id: uuid.UUID) -> Incident:
    row = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=NOW,
        created_received_at=NOW,
        model_version="fall-1.0",
    )
    db_session.add(row)
    await db_session.flush()
    return row


MakeDue = Callable[..., Awaitable[Identification]]


@pytest.fixture
def make_due(db_session: AsyncSession, incident: Incident) -> MakeDue:
    """A participant whose search is due, with or without a face."""
    tracks = iter(range(100))

    async def make(
        vector: list[float] | None = QUERY,
        *,
        model_version: str = MODEL,
        due_at: datetime = NOW,
    ) -> Identification:
        participant = Participant(
            incident_id=incident.id,
            run_id="run-1",
            track_id=next(tracks),
            confidence=0.9,
            model_version="fall-1.0",
        )
        db_session.add(participant)
        await db_session.flush()
        if vector is not None:
            db_session.add(
                ParticipantEmbedding(
                    participant_id=participant.id,
                    embedding=vector,
                    embedding_model_version=model_version,
                )
            )
        identification = Identification(
            incident_id=incident.id,
            participant_id=participant.id,
            next_attempt_at=due_at,
        )
        db_session.add(identification)
        await db_session.flush()
        return identification

    return make


MakePerson = Callable[..., Awaitable[Person]]


@pytest.fixture
def make_person(db_session: AsyncSession, admin: User) -> MakePerson:
    """A searchable person enrolled with the given vectors."""

    async def make(*vectors: list[float], model_version: str = MODEL) -> Person:
        consent = Consent(
            basis="Written consent",
            granted_at=NOW - timedelta(days=10),
            scope=["identification"],
            expires_at=NOW + timedelta(days=300),
            confirmation_ref="HR-1",
        )
        db_session.add(consent)
        await db_session.flush()
        person = Person(
            display_label="P",
            created_by=admin.id,
            active_consent_id=consent.id,
            search_enabled=True,
        )
        db_session.add(person)
        await db_session.flush()
        consent.person_id = person.id
        for vector in vectors:
            db_session.add(
                FaceEmbedding(
                    person_id=person.id, vector=vector, model_version=model_version
                )
            )
        await db_session.flush()
        return person

    return make


async def signals(session: AsyncSession) -> list[tuple[Role, uuid.UUID | None]]:
    rows = await session.scalars(
        select(Notification)
        .where(Notification.kind == NotificationKind.IDENTIFICATION_UPDATE)
        .order_by(Notification.target_role)
    )
    return [(row.target_role, row.incident_id) for row in rows]


async def search(
    factory: async_sessionmaker[AsyncSession], rules: SearchRules = RULES
) -> int:
    return await search_due_identifications(factory, rules, NOW)


async def reloaded(session: AsyncSession, row: Identification) -> Identification:
    await session.refresh(row)
    return row


async def audit_entries(session: AsyncSession) -> list[AuditEntry]:
    return list(
        await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == "identification.search")
            .order_by(AuditEntry.id)
        )
    )


def no_query(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fails the test if the Face DB is queried."""

    async def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the Face DB must not be queried")

    monkeypatch.setattr(identification_search, "top_matches", forbidden)


# Results


@pytest.mark.acceptance("T-ID-02")
async def test_one_close_person_is_presented_as_a_candidate(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    close = await make_person(at(0.75))
    await make_person(at(0.25, axis=2))
    due = await make_due()

    assert await search(factory) == 1

    found = await reloaded(db_session, due)
    assert found.status is IdentificationStatus.CANDIDATE_PRESENTED
    assert found.candidate_person_id == close.id
    assert found.score == pytest.approx(0.75)
    assert (found.model_version, found.attempts, found.next_attempt_at) == (
        MODEL,
        1,
        None,
    )
    [entry] = await audit_entries(db_session)
    assert (entry.object_type, entry.object_id) == (
        AuditObjectType.IDENTIFICATION,
        str(due.id),
    )
    assert (entry.result, entry.reason, entry.actor_id) == (
        AuditResult.SUCCESS,
        "candidate_presented",
        None,
    )
    assert entry.access_context == {
        "incident_id": str(due.incident_id),
        "participant_id": str(due.participant_id),
        "attempt": 1,
    }
    # Who the candidate is stays out of the audit.
    assert str(close.id) not in str(entry.access_context)
    # §11.2 step 7: Operator and Head of Security are told, nothing more.
    assert await signals(db_session) == [
        (Role.HEAD_OF_SECURITY, due.incident_id),
        (Role.OPERATOR, due.incident_id),
    ]


# Every table a search could touch, but its own row and the audit.
UNTOUCHED = (
    "incidents",
    "participants",
    "timers",
    "escalations",
    "clips",
    "persons",
    "consents",
    "face_embeddings",
    "users",
    "cameras",
)


async def snapshot(session: AsyncSession) -> dict[str, list[str]]:
    rows = {}
    for table in UNTOUCHED:
        found = await session.scalars(
            text(f"SELECT t::text FROM {table} t ORDER BY 1")  # noqa: S608 - fixed names
        )
        rows[table] = list(found)
    return rows


@pytest.mark.acceptance("T-ID-06")
async def test_a_clear_match_does_nothing_by_itself(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    # BE-FR-46: a candidate is shown to a person, who decides. No status,
    # escalation, call or person change follows from the match itself.
    await make_person(at(0.99))
    due = await make_due()
    before = await snapshot(db_session)

    assert await search(factory) == 1

    assert await snapshot(db_session) == before
    found = await reloaded(db_session, due)
    assert found.status is IdentificationStatus.CANDIDATE_PRESENTED
    assert found.decided_by is None
    # The only message: the identification's new state, no name, no score.
    notes = (await db_session.scalars(select(Notification))).all()
    assert {note.payload_ref for note in notes} == {"identification.updated"}


@pytest.mark.acceptance("T-ID-02")
async def test_nobody_close_is_no_match(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    await make_person(at(0.25))
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.candidate_person_id, found.score) == (
        IdentificationStatus.NO_MATCH,
        None,
        None,
    )
    assert found.model_version == MODEL


async def test_an_empty_face_db_is_no_match(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
) -> None:
    due = await make_due()

    await search(factory)

    assert (await reloaded(db_session, due)).status is IdentificationStatus.NO_MATCH


@pytest.mark.acceptance("T-ID-07")
async def test_two_close_persons_name_nobody(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    # R3, BE-FR-41.
    await make_person(at(0.75))
    await make_person(at(0.7, axis=2))
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.close_matches) == (IdentificationStatus.AMBIGUOUS, 2)
    assert (found.candidate_person_id, found.score) == (None, None)
    [entry] = await audit_entries(db_session)
    assert (entry.reason, entry.access_context["close_matches"]) == ("ambiguous", 2)


async def test_one_person_with_several_photos_is_one_match(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    # Not ambiguous: the same person twice.
    person = await make_person(at(0.8), at(0.75, axis=2))
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert found.status is IdentificationStatus.CANDIDATE_PRESENTED
    assert found.candidate_person_id == person.id
    # The closest of the person's photos.
    assert found.score == pytest.approx(0.8)


async def test_the_same_face_scores_at_most_one(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    await make_person(QUERY)
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert found.score is not None
    assert found.score == pytest.approx(1.0)
    assert found.score <= 1.0


async def test_top_k_limits_the_persons_compared(
    db_session: AsyncSession, make_person: MakePerson
) -> None:
    for axis, similarity in enumerate((0.9, 0.8, 0.7, 0.6), start=1):
        await make_person(at(similarity, axis=axis))

    found = await top_matches(
        db_session,
        QUERY,
        rules=SearchRules(model_version=MODEL, top_k=2, threshold=0.5, margin=0.1),
        now=NOW,
    )

    assert [round(match.score, 6) for match in found] == [0.9, 0.8]


# Only consented persons are compared (§11.8, R-ID-7)


@pytest.mark.parametrize(
    "change",
    [
        # The flag says no, though the consent pointer is still set.
        pytest.param("UPDATE persons SET search_enabled = false", id="not-searchable"),
        pytest.param(
            "UPDATE persons SET search_enabled = false, status = 'removed', "
            "display_label = NULL, removed_at = now()",
            id="removed",
        ),
        # The flag not yet updated: the consent itself must still be checked.
        pytest.param(
            "UPDATE consents SET status = 'revoked', revoked_at = now()",
            id="revoked-flag-stale",
        ),
        pytest.param("UPDATE consents SET status = 'expired'", id="expired-flag-stale"),
        pytest.param(
            "UPDATE consents SET expires_at = :now", id="ended-before-the-sweep"
        ),
        pytest.param("UPDATE consents SET scope = '{training}'", id="other-scope"),
    ],
)
@pytest.mark.acceptance("T-ID-04")
async def test_persons_without_a_valid_consent_are_not_compared(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
    change: str,
) -> None:
    await make_person(at(0.9))
    await db_session.execute(text(change), {"now": NOW})
    due = await make_due()

    await search(factory)

    assert (await reloaded(db_session, due)).status is IdentificationStatus.NO_MATCH


async def test_a_consent_of_another_person_does_not_count(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    # The pointer is kept by the app, not a foreign key: the query checks
    # that the consent really is this person's.
    first = await make_person(at(0.9))
    other = await make_person(at(0.1, axis=2))
    await db_session.execute(
        update(Consent)
        .where(Consent.person_id == first.id)
        .values(status="revoked", revoked_at=NOW)
    )
    await db_session.execute(
        update(Person)
        .where(Person.id == first.id)
        .values(active_consent_id=other.active_consent_id)
    )
    due = await make_due()

    await search(factory)

    assert (await reloaded(db_session, due)).status is IdentificationStatus.NO_MATCH


async def test_vectors_of_another_model_are_not_compared(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
) -> None:
    await make_person(at(0.9), model_version="older-model")
    due = await make_due()

    await search(factory)

    assert (await reloaded(db_session, due)).status is IdentificationStatus.NO_MATCH


# Preconditions: no query at all (§11.1)


@pytest.mark.acceptance("T-ID-09")
async def test_no_usable_face(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    no_query(monkeypatch)
    due = await make_due(None)

    await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.model_version, found.next_attempt_at) == (
        IdentificationStatus.NO_USABLE_FACE,
        None,
        None,
    )
    [entry] = await audit_entries(db_session)
    assert (entry.result, entry.reason) == (AuditResult.SUCCESS, "no_usable_face")


@pytest.mark.acceptance("T-ID-08")
async def test_another_face_model_is_never_compared(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # §11.6, BE-FR-43.
    await make_person(QUERY)
    no_query(monkeypatch)
    due = await make_due(model_version="insightface-buffalo_l-2.0")

    await search(factory)

    found = await reloaded(db_session, due)
    assert found.status is IdentificationStatus.MODEL_VERSION_MISMATCH
    assert (found.candidate_person_id, found.model_version) == (None, None)


@pytest.mark.parametrize(
    "status", [IncidentStatus.FALSE_ALARM, IncidentStatus.NOT_CONFIRMED]
)
@pytest.mark.acceptance("T-ID-01")
async def test_a_dismissed_incident_is_not_searched(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    incident: Incident,
    monkeypatch: pytest.MonkeyPatch,
    status: IncidentStatus,
) -> None:
    # P2 checked at search time: the operator may have rejected it since.
    no_query(monkeypatch)
    due = await make_due()
    incident.status = status
    await db_session.flush()

    assert await search(factory) == 1

    found = await reloaded(db_session, due)
    assert (found.status, found.next_attempt_at, found.attempts) == (
        IdentificationStatus.PENDING,
        None,
        1,
    )
    [entry] = await audit_entries(db_session)
    assert (entry.result, entry.reason) == (
        AuditResult.DENIED,
        "IDENTIFICATION_NOT_ALLOWED",
    )
    # Nothing changed that anyone may see.
    assert await signals(db_session) == []


@pytest.mark.parametrize(
    "status",
    [IncidentStatus.IN_PROGRESS, IncidentStatus.CONFIRMED, IncidentStatus.CLOSED],
)
async def test_an_incident_in_work_is_searched(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    incident: Incident,
    status: IncidentStatus,
) -> None:
    due = await make_due()
    await db_session.execute(
        update(Incident)
        .where(Incident.id == incident.id)
        .values(status=status, measures="Called the guard")
    )

    await search(factory)

    assert (await reloaded(db_session, due)).status is IdentificationStatus.NO_MATCH


# When searches run


async def test_only_due_searches_run(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
) -> None:
    later = await make_due(due_at=NOW + timedelta(seconds=1))
    done = await make_due(due_at=NOW)
    done.next_attempt_at = None
    await db_session.flush()

    assert await search(factory) == 0
    assert (await reloaded(db_session, later)).status is IdentificationStatus.PENDING


async def test_a_search_runs_once(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
) -> None:
    await make_due()

    assert await search(factory) == 1
    assert await search(factory) == 0
    assert len(await audit_entries(db_session)) == 1


# The Face DB fails (§11.7)


def failing_search(monkeypatch: pytest.MonkeyPatch, error: Exception) -> list[int]:
    calls: list[int] = []

    async def fails(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        raise error

    monkeypatch.setattr(identification_search, "top_matches", fails)
    return calls


class DriverError(Exception):
    def __init__(self, sqlstate: str) -> None:
        super().__init__("boom")
        self.sqlstate = sqlstate


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            ProgrammingError("SELECT ...", {}, DriverError("42P01")), id="error"
        ),
        pytest.param(DBAPIError("SELECT ...", {}, DriverError("57014")), id="timeout"),
    ],
)
async def test_a_failed_search_is_shown_and_tried_again(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    failing_search(monkeypatch, error)
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.attempts, found.next_attempt_at) == (
        IdentificationStatus.DATABASE_UNAVAILABLE,
        1,
        NOW + RETRY_AFTER,
    )
    [entry] = await audit_entries(db_session)
    assert (entry.result, entry.reason) == (
        AuditResult.FAILED,
        "database_unavailable",
    )


async def test_failed_searches_stop_after_the_last_attempt(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = failing_search(
        monkeypatch, ProgrammingError("SELECT ...", {}, DriverError("42P01"))
    )
    due = await make_due()

    for attempt in range(MAX_ATTEMPTS + 1):
        await search_due_identifications(factory, RULES, NOW + attempt * RETRY_AFTER)

    found = await reloaded(db_session, due)
    assert len(calls) == MAX_ATTEMPTS
    assert (found.status, found.attempts, found.next_attempt_at) == (
        IdentificationStatus.DATABASE_UNAVAILABLE,
        MAX_ATTEMPTS,
        None,
    )
    assert len(await audit_entries(db_session)) == MAX_ATTEMPTS


async def test_a_retry_that_works_gives_the_result(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    person = await make_person(at(0.75))
    due = await make_due()
    with monkeypatch.context() as patched:
        failing_search(
            patched, ProgrammingError("SELECT ...", {}, DriverError("42P01"))
        )
        await search(factory)

    await search_due_identifications(factory, RULES, NOW + RETRY_AFTER)

    found = await reloaded(db_session, due)
    assert (found.status, found.candidate_person_id, found.attempts) == (
        IdentificationStatus.CANDIDATE_PRESENTED,
        person.id,
        2,
    )


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            OperationalError("SELECT ...", {}, Exception("lost")), id="connection"
        ),
        pytest.param(
            DBAPIError("SELECT ...", {}, DriverError("08006")), id="sqlstate-08"
        ),
    ],
)
async def test_an_unreachable_database_saves_nothing(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
) -> None:
    # Raised for the worker's wait; the search runs again afterwards.
    failing_search(monkeypatch, error)
    due = await make_due()

    with pytest.raises(DBAPIError):
        await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.attempts, found.next_attempt_at) == (
        IdentificationStatus.PENDING,
        0,
        NOW,
    )


async def test_a_bug_in_one_search_does_not_stop_the_others(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    first = await make_due(due_at=NOW - timedelta(seconds=1))
    second = await make_due()
    real = decide
    calls = 0

    def broken_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("bug")
        return real(*args, **kwargs)

    monkeypatch.setattr(identification_search, "decide", broken_once)
    broken: set[uuid.UUID] = set()

    with caplog.at_level(logging.ERROR):
        ran = await search_due_identifications(factory, RULES, NOW, broken=broken)

    assert ran == 1
    assert broken == {first.id}
    ended = await reloaded(db_session, first)
    # Ended: never searched, and not shown as running any more.
    assert (ended.status, ended.next_attempt_at) == (IdentificationStatus.PENDING, None)
    assert (await reloaded(db_session, second)).status is IdentificationStatus.NO_MATCH
    assert f"identification {first.id} failed, not tried again" in caplog.text
    # The screens are told it stopped.
    assert (Role.OPERATOR, first.incident_id) in await signals(db_session)
    # Left out of later calls with the same set.
    assert await search_due_identifications(factory, RULES, NOW, broken=broken) == 0


async def test_a_slow_search_is_cut_off(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A real statement timeout: the alarm never waits on the Face DB.
    monkeypatch.setattr(identification_search, "SEARCH_TIMEOUT_MS", 50)

    async def slow(session: AsyncSession, *args: Any, **kwargs: Any) -> Any:
        await session.execute(text("SELECT pg_sleep(5)"))
        raise AssertionError("not cut off")

    monkeypatch.setattr(identification_search, "top_matches", slow)
    due = await make_due()

    await search(factory)

    found = await reloaded(db_session, due)
    assert found.status is IdentificationStatus.DATABASE_UNAVAILABLE


async def test_a_search_that_cannot_be_ended_stays_broken(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ending it is best effort: a second failure is logged, not raised.
    due = await make_due()

    def broken_decide(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("bug")

    async def broken_announce(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("bug too")

    monkeypatch.setattr(identification_search, "decide", broken_decide)
    monkeypatch.setattr(
        identification_search, "announce_identification", broken_announce
    )
    broken: set[uuid.UUID] = set()

    assert await search_due_identifications(factory, RULES, NOW, broken=broken) == 0

    assert broken == {due.id}
    assert f"could not end identification {due.id}" in caplog.text


async def test_an_incident_dismissed_during_the_search_gets_no_result(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    make_person: MakePerson,
    incident: Incident,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P2 is checked again, locked, before the result is saved.
    await make_person(at(0.75))
    due = await make_due()
    real = top_matches

    async def dismissed_meanwhile(
        session: AsyncSession, *args: Any, **kwargs: Any
    ) -> Any:
        found = await real(session, *args, **kwargs)
        await session.execute(
            update(Incident)
            .where(Incident.id == incident.id)
            .values(status=IncidentStatus.FALSE_ALARM)
        )
        return found

    monkeypatch.setattr(identification_search, "top_matches", dismissed_meanwhile)

    await search(factory)

    found = await reloaded(db_session, due)
    assert (found.status, found.candidate_person_id, found.next_attempt_at) == (
        IdentificationStatus.PENDING,
        None,
        None,
    )
    [entry] = await audit_entries(db_session)
    assert (entry.result, entry.reason) == (
        AuditResult.DENIED,
        "IDENTIFICATION_NOT_ALLOWED",
    )
    assert await signals(db_session) == []


async def test_saving_the_result_is_not_under_the_search_timeout(
    db_session: AsyncSession,
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # SET LOCAL outlives the savepoint: a slow save (a lock wait) must not
    # be cut off and taken for a Face DB outage.
    before = (await db_session.execute(text("SHOW statement_timeout"))).scalar()
    seen: list[str | None] = []
    real = announce_identification

    async def spy(session: AsyncSession, identification: Identification) -> None:
        seen.append((await session.execute(text("SHOW statement_timeout"))).scalar())
        await real(session, identification)

    monkeypatch.setattr(identification_search, "announce_identification", spy)
    await make_due()

    await search(factory)

    assert seen == [before]
    assert before != f"{identification_search.SEARCH_TIMEOUT_MS}ms"


# What the searches tell the health check (§18.6)


async def test_a_search_that_reached_the_face_db_says_so(
    factory: async_sessionmaker[AsyncSession], make_due: MakeDue
) -> None:
    await make_due()
    face_db = FaceDbHealth(available=False)

    await search_due_identifications(factory, RULES, NOW, face_db=face_db)

    assert face_db.available is True


@pytest.mark.acceptance("T-ID-10")
async def test_a_failed_search_says_the_face_db_is_unavailable(
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failing_search(monkeypatch, DBAPIError("SELECT ...", {}, DriverError("57014")))
    await make_due()
    face_db = FaceDbHealth(available=True)

    await search_due_identifications(factory, RULES, NOW, face_db=face_db)

    assert face_db.available is False


@pytest.mark.parametrize(
    "changes",
    [
        {"vector": None},  # no usable face
        {"model_version": "another-model-2.0"},
    ],
)
async def test_a_search_without_a_query_tells_nothing(
    factory: async_sessionmaker[AsyncSession],
    make_due: MakeDue,
    monkeypatch: pytest.MonkeyPatch,
    changes: dict[str, Any],
) -> None:
    # It never asked the Face DB, so it knows nothing about it.
    no_query(monkeypatch)
    await make_due(**changes)
    face_db = FaceDbHealth()

    await search_due_identifications(factory, RULES, NOW, face_db=face_db)

    assert face_db.available is None
