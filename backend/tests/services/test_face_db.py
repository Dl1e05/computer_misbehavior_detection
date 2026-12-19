"""Managing consents and persons (SRS §8.8, §11.8; BE-FR-39, 64, 65)."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Consent, FaceEmbedding, Person, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.face import EMBEDDING_DIM, ConsentStatus, PersonStatus
from app.domain.incident import Role
from app.services import face_db
from app.services.changes import Actor, ChangeFailed
from app.services.face_db import (
    NewConsent,
    SweepResult,
    add_embedding,
    create_consent,
    create_person,
    expire_consents,
    remove_person,
    set_consent_status,
    update_person,
)

NOW = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
LABEL = "Ivan Petrov, security guard"
MODEL = "insightface-buffalo_l-1.0"
UNIT = [1.0] + [0.0] * (EMBEDDING_DIM - 1)


def consent_data(**changes: Any) -> NewConsent:
    values: dict[str, Any] = {
        "basis": "Written consent, employment contract annex 3",
        "granted_at": NOW - timedelta(days=10),
        "scope": ["identification"],
        "expires_at": NOW + timedelta(days=365),
        "confirmation_ref": "HR-2026-0042",
    }
    return NewConsent(**(values | changes))


@pytest.fixture
async def actor(db_session: AsyncSession) -> Actor:
    user = User(login="adm-face", password_hash="x", role=Role.ADMINISTRATOR)
    db_session.add(user)
    await db_session.flush()
    return Actor(id=user.id, role=user.role, request_id="req-1")


async def new_consent(
    session: AsyncSession,
    actor: Actor,
    *,
    person_id: uuid.UUID | None = None,
    **changes: Any,
) -> Consent:
    return await create_consent(
        session, consent_data(**changes), person_id=person_id, actor=actor, now=NOW
    )


async def new_person(session: AsyncSession, actor: Actor) -> tuple[Person, Consent]:
    consent = await new_consent(session, actor)
    person = await create_person(
        session, display_label=LABEL, consent_id=consent.id, actor=actor, now=NOW
    )
    return person, consent


async def add_vector(session: AsyncSession, person: Person) -> None:
    session.add(
        FaceEmbedding(
            person_id=person.id,
            vector=[1.0] + [0.0] * (EMBEDDING_DIM - 1),
            model_version="insightface-buffalo_l-1.0",
        )
    )
    await session.flush()


async def vectors(session: AsyncSession, person: Person) -> int:
    statement = select(func.count()).where(FaceEmbedding.person_id == person.id)
    return await session.scalar(statement) or 0


async def entries(session: AsyncSession, action: str) -> list[AuditEntry]:
    statement = (
        select(AuditEntry).where(AuditEntry.action == action).order_by(AuditEntry.id)
    )
    return list(await session.scalars(statement))


async def refused(call: Any) -> ChangeFailed:
    with pytest.raises(ChangeFailed) as failed:
        await call
    return failed.value


def no_personal_data(entry: AuditEntry) -> None:
    # Labels and consent text are personal data: never in the audit.
    text = repr(entry.access_context) + repr(entry.reason)
    assert "Ivan" not in text
    assert "annex" not in text
    assert "HR-2026" not in text


# Consents


async def test_consent_is_recorded_unlinked(
    db_session: AsyncSession, actor: Actor
) -> None:
    consent = await new_consent(db_session, actor)

    assert consent.person_id is None
    assert consent.status is ConsentStatus.VALID
    assert consent.scope == ["identification"]
    (entry,) = await entries(db_session, "consent.create")
    assert (entry.object_type, entry.object_id, entry.actor_id) == (
        AuditObjectType.CONSENT,
        str(consent.id),
        actor.id,
    )
    assert entry.access_context == {"request_id": "req-1"}


@pytest.mark.parametrize(
    ("changes", "code"),
    [
        ({"expires_at": NOW - timedelta(days=10)}, "EXPIRES_BEFORE_GRANTED"),
        (
            {"granted_at": NOW + timedelta(days=1), "expires_at": NOW + timedelta(2)},
            "GRANTED_IN_FUTURE",
        ),
        (
            {"granted_at": NOW - timedelta(days=9), "expires_at": NOW},
            "CONSENT_EXPIRED",
        ),
    ],
)
async def test_consent_dates_are_checked(
    db_session: AsyncSession, actor: Actor, changes: dict[str, Any], code: str
) -> None:
    failure = await refused(new_consent(db_session, actor, **changes))

    assert (failure.status, failure.code) == (400, code)
    assert await db_session.scalar(select(func.count()).select_from(Consent)) == 0


async def test_later_consent_of_a_person_keeps_the_longest(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, first = await new_person(db_session, actor)
    longer = await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=700)
    )

    assert longer.person_id == person.id
    assert (person.search_enabled, person.active_consent_id) == (True, longer.id)
    unlinked, linked = await entries(db_session, "consent.create")
    assert unlinked.access_context == {"request_id": "req-1"}
    assert linked.access_context["person_id"] == str(person.id)


async def test_active_consent_is_the_longest_not_the_first(
    db_session: AsyncSession, actor: Actor
) -> None:
    # Ids are random, so the consent with the smaller id is made the
    # shorter one: picking "the first" by id can then never pass.
    person, first = await new_person(db_session, actor)
    second = await new_consent(db_session, actor, person_id=person.id)
    shorter, longer = sorted([first, second], key=lambda consent: consent.id)
    shorter.expires_at = NOW + timedelta(days=100)
    longer.expires_at = NOW + timedelta(days=200)
    await db_session.flush()

    await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=50)
    )

    assert person.active_consent_id == longer.id


async def test_consent_for_an_unknown_or_removed_person_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    unknown = await refused(new_consent(db_session, actor, person_id=uuid.uuid4()))
    person, _ = await new_person(db_session, actor)
    await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )
    removed = await refused(new_consent(db_session, actor, person_id=person.id))

    assert (unknown.status, unknown.code) == (404, "NOT_FOUND")
    assert (removed.status, removed.code) == (409, "PERSON_REMOVED")


# Persons


async def test_person_is_created_with_its_consent(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)

    assert (person.display_label, person.status) == (LABEL, PersonStatus.ACTIVE)
    assert (person.search_enabled, person.active_consent_id) == (True, consent.id)
    assert (person.created_by, consent.person_id) == (actor.id, person.id)
    (entry,) = await entries(db_session, "person.create")
    assert (entry.object_type, entry.object_id) == (
        AuditObjectType.PERSON,
        str(person.id),
    )
    assert entry.access_context["consent_id"] == str(consent.id)
    no_personal_data(entry)


async def test_consent_cannot_serve_two_persons(
    db_session: AsyncSession, actor: Actor
) -> None:
    _, consent = await new_person(db_session, actor)

    failure = await refused(
        create_person(
            db_session,
            display_label="Other",
            consent_id=consent.id,
            actor=actor,
            now=NOW,
        )
    )

    assert (failure.status, failure.code) == (409, "CONSENT_IN_USE")


@pytest.mark.parametrize(
    "make_unusable",
    [
        pytest.param(
            {"status": ConsentStatus.REVOKED, "revoked_at": NOW}, id="revoked"
        ),
        pytest.param({"status": ConsentStatus.EXPIRED}, id="expired"),
        pytest.param({"expires_at": NOW}, id="ran-out"),
        pytest.param({"scope": ["marketing"]}, id="other-scope"),
    ],
)
@pytest.mark.acceptance("T-CFG-02")
async def test_person_needs_a_consent_that_allows_search(
    db_session: AsyncSession, actor: Actor, make_unusable: dict[str, Any]
) -> None:
    consent = await new_consent(db_session, actor)
    for name, value in make_unusable.items():
        setattr(consent, name, value)
    await db_session.flush()

    failure = await refused(
        create_person(
            db_session, display_label=LABEL, consent_id=consent.id, actor=actor, now=NOW
        )
    )

    assert (failure.status, failure.code) == (409, "CONSENT_NOT_VALID")
    assert await db_session.scalar(select(func.count()).select_from(Person)) == 0


async def test_person_with_an_unknown_consent_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    failure = await refused(
        create_person(
            db_session,
            display_label=LABEL,
            consent_id=uuid.uuid4(),
            actor=actor,
            now=NOW,
        )
    )

    assert (failure.status, failure.code) == (404, "NOT_FOUND")


async def test_label_is_changed(db_session: AsyncSession, actor: Actor) -> None:
    person, _ = await new_person(db_session, actor)
    version = person.version

    changed = await update_person(
        db_session,
        person.id,
        expected_version=version,
        display_label="Ivan P.",
        actor=actor,
    )
    same = await update_person(
        db_session,
        person.id,
        expected_version=changed.version,
        display_label="Ivan P.",
        actor=actor,
    )

    assert (same.display_label, same.version) == ("Ivan P.", version + 1)
    (entry,) = await entries(db_session, "person.update")
    assert entry.access_context["changed"] == ["display_label"]
    no_personal_data(entry)


async def test_stale_version_is_refused(db_session: AsyncSession, actor: Actor) -> None:
    person, _ = await new_person(db_session, actor)

    failure = await refused(
        update_person(
            db_session,
            person.id,
            expected_version=person.version - 1,
            display_label="X",
            actor=actor,
        )
    )

    assert (failure.status, failure.code) == (409, "VERSION_CHANGED")
    assert failure.current_version == person.version


async def test_removal_leaves_a_tombstone(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, first = await new_person(db_session, actor)
    second = await new_consent(db_session, actor, person_id=person.id)
    await add_vector(db_session, person)
    await add_vector(db_session, person)

    removed = await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )

    assert (removed.status, removed.removed_at, removed.display_label) == (
        PersonStatus.REMOVED,
        NOW,
        None,
    )
    assert (removed.search_enabled, removed.active_consent_id) == (False, None)
    assert await vectors(db_session, person) == 0
    for consent in (first, second):
        await db_session.refresh(consent)
        assert (consent.status, consent.revoked_at) == (ConsentStatus.REVOKED, NOW)
    (entry,) = await entries(db_session, "person.remove")
    assert entry.access_context["consents_revoked"] == 2
    assert entry.access_context["vectors_deleted"] == 2


async def test_removed_person_cannot_be_changed_or_removed_again(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, _ = await new_person(db_session, actor)
    await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )

    again = await refused(
        remove_person(
            db_session, person.id, expected_version=person.version, actor=actor, now=NOW
        )
    )
    relabel = await refused(
        update_person(
            db_session,
            person.id,
            expected_version=person.version,
            display_label="X",
            actor=actor,
        )
    )

    assert again.code == relabel.code == "PERSON_REMOVED"


async def test_removal_keeps_closed_consents_as_they_were(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)
    later = await new_consent(db_session, actor, person_id=person.id)
    await set_consent_status(
        db_session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.EXPIRED,
        actor=actor,
        now=NOW,
    )
    await db_session.refresh(person)

    await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )

    await db_session.refresh(consent)
    await db_session.refresh(later)
    assert (consent.status, consent.revoked_at) == (ConsentStatus.EXPIRED, None)
    assert later.status is ConsentStatus.REVOKED


# Revoking and expiring consents (BE-FR-65)


async def test_revoking_the_only_consent_stops_search_and_deletes_vectors(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)
    await add_vector(db_session, person)

    revoked = await set_consent_status(
        db_session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )

    assert (revoked.status, revoked.revoked_at) == (ConsentStatus.REVOKED, NOW)
    await db_session.refresh(person)
    assert (person.search_enabled, person.active_consent_id) == (False, None)
    assert await vectors(db_session, person) == 0
    (entry,) = await entries(db_session, "consent.status")
    assert entry.access_context == {
        "request_id": "req-1",
        "status": "revoked",
        "person_id": str(person.id),
        "search_enabled": False,
        "vectors_deleted": 1,
    }
    # And no new vector can be added (the trigger, ТЗ §10.3).
    with pytest.raises(IntegrityError, match="valid consent"):
        async with db_session.begin_nested():
            await add_vector(db_session, person)


async def test_another_valid_consent_keeps_the_person_searchable(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, longest = await new_person(db_session, actor)
    other = await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=30)
    )
    await add_vector(db_session, person)

    await set_consent_status(
        db_session,
        longest.id,
        expected_version=longest.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )

    await db_session.refresh(person)
    assert (person.search_enabled, person.active_consent_id) == (True, other.id)
    assert await vectors(db_session, person) == 1


async def test_consent_marked_expired_by_hand(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)

    expired = await set_consent_status(
        db_session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.EXPIRED,
        actor=actor,
        now=NOW,
    )

    assert (expired.status, expired.revoked_at) == (ConsentStatus.EXPIRED, None)
    await db_session.refresh(person)
    assert person.search_enabled is False


async def test_unlinked_consent_can_be_revoked(
    db_session: AsyncSession, actor: Actor
) -> None:
    consent = await new_consent(db_session, actor)

    revoked = await set_consent_status(
        db_session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )

    assert revoked.status is ConsentStatus.REVOKED
    (entry,) = await entries(db_session, "consent.status")
    assert entry.access_context == {"request_id": "req-1", "status": "revoked"}


async def test_consent_linked_since_it_was_read_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    # Read unlinked, then given to a person: linking steps the version, so
    # the old copy cannot revoke it without the person following.
    consent = await new_consent(db_session, actor)
    read_version = consent.version
    await create_person(
        db_session, display_label=LABEL, consent_id=consent.id, actor=actor, now=NOW
    )

    failure = await refused(
        set_consent_status(
            db_session,
            consent.id,
            expected_version=read_version,
            status=ConsentStatus.REVOKED,
            actor=actor,
            now=NOW,
        )
    )

    assert (failure.code, failure.current_version) == (
        "VERSION_CHANGED",
        read_version + 1,
    )


async def test_consent_status_refusals(db_session: AsyncSession, actor: Actor) -> None:
    _, consent = await new_person(db_session, actor)
    version = consent.version

    back_to_valid = await refused(
        set_consent_status(
            db_session,
            consent.id,
            expected_version=version,
            status=ConsentStatus.VALID,
            actor=actor,
            now=NOW,
        )
    )
    stale = await refused(
        set_consent_status(
            db_session,
            consent.id,
            expected_version=version - 1,
            status=ConsentStatus.REVOKED,
            actor=actor,
            now=NOW,
        )
    )
    unknown = await refused(
        set_consent_status(
            db_session,
            uuid.uuid4(),
            expected_version=1,
            status=ConsentStatus.REVOKED,
            actor=actor,
            now=NOW,
        )
    )
    await set_consent_status(
        db_session,
        consent.id,
        expected_version=version,
        status=ConsentStatus.EXPIRED,
        actor=actor,
        now=NOW,
    )
    closed = await refused(
        set_consent_status(
            db_session,
            consent.id,
            expected_version=consent.version,
            status=ConsentStatus.REVOKED,
            actor=actor,
            now=NOW,
        )
    )

    assert (back_to_valid.status, back_to_valid.code) == (400, "STATUS_NOT_ALLOWED")
    assert (stale.status, stale.code) == (409, "VERSION_CHANGED")
    assert (unknown.status, unknown.code) == (404, "NOT_FOUND")
    assert (closed.status, closed.code) == (409, "CONSENT_CLOSED")


async def test_every_success_is_audited_as_success(
    db_session: AsyncSession, actor: Actor
) -> None:
    await new_person(db_session, actor)

    results = set(await db_session.scalars(select(AuditEntry.result)))
    assert results == {AuditResult.SUCCESS}


# Adding face vectors (BE-FR-67)


async def embed(
    session: AsyncSession,
    actor: Actor,
    person_id: uuid.UUID,
    *,
    vector: list[float] = UNIT,
    model_version: str = MODEL,
    now: datetime = NOW,
) -> FaceEmbedding:
    return await add_embedding(
        session,
        person_id,
        vector=vector,
        model_version=model_version,
        active_model_version=MODEL,
        actor=actor,
        now=now,
    )


async def test_vector_is_stored_and_audited_without_itself(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, _ = await new_person(db_session, actor)
    # At the edge of the tolerance once rounded: the table must agree.
    edge = [1.0100000001] + [0.0] * (EMBEDDING_DIM - 1)

    embedding = await embed(db_session, actor, person.id, vector=edge)

    assert (embedding.person_id, embedding.model_version) == (person.id, MODEL)
    assert await vectors(db_session, person) == 1
    (entry,) = await entries(db_session, "face_embedding.create")
    assert (entry.object_type, entry.object_id) == (
        AuditObjectType.PERSON,
        str(person.id),
    )
    assert entry.access_context == {
        "request_id": "req-1",
        "embedding_id": str(embedding.id),
        "model_version": MODEL,
    }


@pytest.mark.parametrize(
    "vector",
    [
        pytest.param(UNIT[:-1], id="511"),
        pytest.param([0.5] + [0.0] * (EMBEDDING_DIM - 1), id="short"),
        pytest.param([float("nan")] + [0.0] * (EMBEDDING_DIM - 1), id="nan"),
    ],
)
async def test_bad_vector_is_refused(
    db_session: AsyncSession, actor: Actor, vector: list[float]
) -> None:
    person, _ = await new_person(db_session, actor)

    failure = await refused(embed(db_session, actor, person.id, vector=vector))

    assert (failure.status, failure.code) == (400, "INVALID_EMBEDDING")
    assert await vectors(db_session, person) == 0


async def test_vector_of_another_model_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    # §11.6: vectors of two models cannot be compared.
    person, _ = await new_person(db_session, actor)

    failure = await refused(
        embed(db_session, actor, person.id, model_version="insightface-antelope-2")
    )

    assert (failure.status, failure.code) == (409, "MODEL_VERSION_MISMATCH")
    assert await vectors(db_session, person) == 0


async def test_vector_for_an_unknown_or_removed_person_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    unknown = await refused(embed(db_session, actor, uuid.uuid4()))
    person, _ = await new_person(db_session, actor)
    await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )
    removed = await refused(embed(db_session, actor, person.id))

    assert (unknown.status, unknown.code) == (404, "NOT_FOUND")
    assert (removed.status, removed.code) == (409, "PERSON_REMOVED")


async def test_vector_for_a_person_without_consent_is_refused(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)
    await set_consent_status(
        db_session,
        consent.id,
        expected_version=consent.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )

    failure = await refused(embed(db_session, actor, person.id))

    assert (failure.status, failure.code) == (409, "PERSON_NOT_SEARCHABLE")


async def test_vector_after_the_end_date_is_refused_before_the_sweep(
    db_session: AsyncSession, actor: Actor
) -> None:
    # Still marked searchable (the sweep has not run), but the consent has
    # ended: the trigger would let it in, the service must not.
    person, consent = await new_person(db_session, actor)
    assert person.search_enabled

    failure = await refused(embed(db_session, actor, person.id, now=consent.expires_at))

    assert (failure.status, failure.code) == (409, "PERSON_NOT_SEARCHABLE")
    assert await vectors(db_session, person) == 0


# The expiry sweep (BE-FR-65)


async def sweep(session: AsyncSession, now: datetime) -> int:
    return (await expire_consents(session, now=now)).expired


async def test_sweep_expires_the_only_consent(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)
    await embed(db_session, actor, person.id)
    await embed(db_session, actor, person.id)

    # Due at its end date exactly: a consent allows search only before it.
    expired = await sweep(db_session, consent.expires_at)

    assert expired == 1
    await db_session.refresh(consent)
    await db_session.refresh(person)
    assert (consent.status, consent.revoked_at) == (ConsentStatus.EXPIRED, None)
    assert (person.search_enabled, person.active_consent_id) == (False, None)
    assert await vectors(db_session, person) == 0
    (entry,) = await entries(db_session, "consent.expired")
    assert (entry.actor_id, entry.actor_role, entry.result) == (
        None,
        None,
        AuditResult.SUCCESS,
    )
    assert (entry.object_type, entry.object_id) == (
        AuditObjectType.CONSENT,
        str(consent.id),
    )
    assert entry.access_context == {
        "trigger": "TIMER",
        "person_id": str(person.id),
        "search_enabled": False,
        "vectors_deleted": 2,
    }


async def test_sweep_keeps_a_person_with_another_consent(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, longest = await new_person(db_session, actor)
    shorter = await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=30)
    )
    await embed(db_session, actor, person.id)

    expired = await sweep(db_session, NOW + timedelta(days=31))

    assert expired == 1
    await db_session.refresh(shorter)
    await db_session.refresh(longest)
    await db_session.refresh(person)
    assert (shorter.status, longest.status) == (
        ConsentStatus.EXPIRED,
        ConsentStatus.VALID,
    )
    assert (person.search_enabled, person.active_consent_id) == (True, longest.id)
    assert await vectors(db_session, person) == 1


async def test_sweep_expires_unlinked_consents(
    db_session: AsyncSession, actor: Actor
) -> None:
    consent = await new_consent(db_session, actor)

    expired = await sweep(db_session, consent.expires_at + timedelta(seconds=1))

    assert expired == 1
    await db_session.refresh(consent)
    assert consent.status is ConsentStatus.EXPIRED
    (entry,) = await entries(db_session, "consent.expired")
    assert entry.access_context == {"trigger": "TIMER"}


async def test_sweep_leaves_current_and_closed_consents(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, current = await new_person(db_session, actor)
    revoked = await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=1)
    )
    await set_consent_status(
        db_session,
        revoked.id,
        expected_version=revoked.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )
    unlinked = await new_consent(db_session, actor)

    expired = await sweep(db_session, current.expires_at - timedelta(seconds=1))

    assert expired == 0
    for consent, status in [
        (current, ConsentStatus.VALID),
        (revoked, ConsentStatus.REVOKED),
        (unlinked, ConsentStatus.VALID),
    ]:
        await db_session.refresh(consent)
        assert consent.status is status
    assert await entries(db_session, "consent.expired") == []


async def test_sweep_keeps_a_revoked_consent_revoked(
    db_session: AsyncSession, actor: Actor
) -> None:
    # Both are past their end; only the valid one expires. A revocation is
    # a legal record and is never rewritten.
    person, valid = await new_person(db_session, actor)
    revoked = await new_consent(
        db_session, actor, person_id=person.id, expires_at=NOW + timedelta(days=1)
    )
    await set_consent_status(
        db_session,
        revoked.id,
        expected_version=revoked.version,
        status=ConsentStatus.REVOKED,
        actor=actor,
        now=NOW,
    )

    expired = await sweep(db_session, NOW + timedelta(days=400))

    assert expired == 1
    await db_session.refresh(valid)
    await db_session.refresh(revoked)
    assert valid.status is ConsentStatus.EXPIRED
    assert (revoked.status, revoked.revoked_at) == (ConsentStatus.REVOKED, NOW)


async def test_sweep_takes_a_batch_at_a_time(
    db_session: AsyncSession, actor: Actor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(face_db, "SWEEP_BATCH", 1)
    first, _ = await new_person(db_session, actor)
    second, _ = await new_person(db_session, actor)
    later = NOW + timedelta(days=400)
    # A full batch asks for another at once; a short one does not.
    results = [await expire_consents(db_session, now=later) for _ in range(3)]

    assert results == [
        SweepResult(expired=1, more=True),
        SweepResult(expired=1, more=True),
        SweepResult(expired=0, more=False),
    ]
    for person in (first, second):
        await db_session.refresh(person)
        assert person.search_enabled is False


async def test_full_batch_of_unlinked_consents_asks_for_more(
    db_session: AsyncSession, actor: Actor, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(face_db, "SWEEP_BATCH", 1)
    await new_consent(db_session, actor)
    later = NOW + timedelta(days=400)

    assert await expire_consents(db_session, now=later) == SweepResult(1, more=True)
    assert await expire_consents(db_session, now=later) == SweepResult(0, more=False)


async def test_two_consents_ending_together_count_vectors_once(
    db_session: AsyncSession, actor: Actor
) -> None:
    # Added up, the entries must give the vectors really deleted.
    person, _ = await new_person(db_session, actor)
    await new_consent(db_session, actor, person_id=person.id)
    await embed(db_session, actor, person.id)
    await embed(db_session, actor, person.id)

    assert await sweep(db_session, NOW + timedelta(days=400)) == 2

    found = await entries(db_session, "consent.expired")
    counted = [entry.access_context.get("vectors_deleted") for entry in found]
    assert sorted(counted, key=str) == [2, None]
    assert all(entry.access_context["search_enabled"] is False for entry in found)


async def test_bad_vector_for_an_unknown_person_is_not_found(
    db_session: AsyncSession, actor: Actor
) -> None:
    # The id is what to fix, not the vector.
    failure = await refused(
        embed(db_session, actor, uuid.uuid4(), vector=UNIT[:10], model_version="x")
    )

    assert (failure.status, failure.code) == (404, "NOT_FOUND")


async def test_consent_of_a_removed_person_is_closed(
    db_session: AsyncSession, actor: Actor
) -> None:
    person, consent = await new_person(db_session, actor)
    await remove_person(
        db_session, person.id, expected_version=person.version, actor=actor, now=NOW
    )
    await db_session.refresh(consent)

    failure = await refused(
        set_consent_status(
            db_session,
            consent.id,
            expected_version=consent.version,
            status=ConsentStatus.EXPIRED,
            actor=actor,
            now=NOW,
        )
    )

    assert (failure.status, failure.code) == (409, "CONSENT_CLOSED")


async def test_granted_a_little_ahead_of_the_server_clock(
    db_session: AsyncSession, actor: Actor
) -> None:
    # A browser clock a few seconds fast fills in "now".
    consent = await new_consent(
        db_session, actor, granted_at=NOW + timedelta(seconds=30)
    )
    failure = await refused(
        new_consent(db_session, actor, granted_at=NOW + timedelta(minutes=2))
    )

    assert consent.granted_at == NOW + timedelta(seconds=30)
    assert (failure.status, failure.code) == (400, "GRANTED_IN_FUTURE")
