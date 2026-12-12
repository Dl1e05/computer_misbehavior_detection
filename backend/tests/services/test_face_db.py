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
from app.services.changes import Actor, ChangeFailed
from app.services.face_db import (
    NewConsent,
    create_consent,
    create_person,
    remove_person,
    set_consent_status,
    update_person,
)

NOW = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
LABEL = "Ivan Petrov, security guard"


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
