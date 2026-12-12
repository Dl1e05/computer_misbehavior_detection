"""Managing the Face DB: consents and persons (SRS §8.8, §11.8; rows 17-20).

The rule everything here keeps: a person can be searched only while one of
their consents allows it (BE-FR-39, ТЗ §10.3). So after every change to a
person or a consent, the person's search_enabled and active_consent_id are
worked out again in the same transaction, and a person who can no longer
be searched loses every face vector at once (BE-FR-65).

The consent comes first: a consent is created unlinked, and a person is
created with it, so no person ever exists without one. Later consents of
that person are created with its id.

Face vectors are added here too, never changed, and never given back: no
function returns a vector to show (§7, principle 7).

Lock order: the person, then its consents. Nothing here commits; the
caller does. Audit entries name what changed, never a label, a consent's
text or a vector: those are personal data.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Consent, FaceEmbedding, Person
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.face import (
    ConsentStatus,
    PersonStatus,
    allows_search,
    vector_problem,
)
from app.domain.state_machine import Actor as Trigger
from app.services.changes import (
    Actor,
    ChangeFailed,
    not_found,
    success_entry,
    version_changed,
)

CONSENT_CREATE = "consent.create"
CONSENT_STATUS = "consent.status"
PERSON_CREATE = "person.create"
PERSON_UPDATE = "person.update"
PERSON_REMOVE = "person.remove"
EMBEDDING_ADD = "face_embedding.create"
# Written by the expiry sweep, not by a person.
CONSENT_EXPIRED = "consent.expired"

# Persons (and unlinked consents) handled by one sweep: keeps its
# transaction short. A full batch asks for another sweep at once.
SWEEP_BATCH = 100
# How far ahead of the server's clock a granted_at may be: a browser that
# fills in "now" from a clock a little fast must not be refused.
CLOCK_TOLERANCE = timedelta(seconds=60)

# The statuses a consent may be set to by hand (§8.8); both are final.
CLOSING_STATUSES = frozenset({ConsentStatus.REVOKED, ConsentStatus.EXPIRED})


@dataclass(frozen=True)
class SweepResult:
    expired: int
    # A batch was full: there may be more due now, so sweep again soon.
    more: bool


@dataclass(frozen=True)
class NewConsent:
    basis: str
    granted_at: datetime
    scope: list[str]
    expires_at: datetime
    confirmation_ref: str


async def create_consent(
    session: AsyncSession,
    new: NewConsent,
    *,
    person_id: uuid.UUID | None,
    actor: Actor,
    now: datetime,
) -> Consent:
    """Records a consent, unlinked or for an existing person.

    Raises ChangeFailed; the caller commits.
    """
    if new.expires_at <= new.granted_at:
        raise ChangeFailed(
            400, "EXPIRES_BEFORE_GRANTED", "The consent must end after it starts."
        )
    if new.granted_at > now + CLOCK_TOLERANCE:
        raise ChangeFailed(
            400, "GRANTED_IN_FUTURE", "The consent cannot be granted in the future."
        )
    if new.expires_at <= now:
        raise ChangeFailed(400, "CONSENT_EXPIRED", "The consent has already ended.")
    person = None
    if person_id is not None:
        person = await _locked_person(session, person_id)
    consent = Consent(
        person_id=person_id,
        basis=new.basis,
        granted_at=new.granted_at,
        scope=list(new.scope),
        expires_at=new.expires_at,
        confirmation_ref=new.confirmation_ref,
    )
    session.add(consent)
    await session.flush()
    session.add(
        success_entry(
            CONSENT_CREATE,
            AuditObjectType.CONSENT,
            consent.id,
            actor,
            person_id=str(person_id) if person_id is not None else None,
        )
    )
    if person is not None:
        await _recompute_search(session, person, now=now)
    await session.flush()
    return consent


async def create_person(
    session: AsyncSession,
    *,
    display_label: str,
    consent_id: uuid.UUID,
    actor: Actor,
    now: datetime,
) -> Person:
    """Creates a person with a consent that allows search (BE-FR-64).

    Raises ChangeFailed; the caller commits.
    """
    consent = await session.scalar(
        select(Consent)
        .where(Consent.id == consent_id)
        # Locked until commit: two persons cannot take the same consent.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if consent is None:
        raise not_found("Consent")
    if consent.person_id is not None:
        raise ChangeFailed(
            409, "CONSENT_IN_USE", "The consent belongs to another person."
        )
    if not allows_search(consent.status, consent.scope, consent.expires_at, now):
        raise ChangeFailed(
            409,
            "CONSENT_NOT_VALID",
            "The consent must be valid, current and cover identification.",
        )
    person = Person(display_label=display_label, created_by=actor.id)
    session.add(person)
    await session.flush()
    consent.person_id = person.id
    await _recompute_search(session, person, now=now)
    session.add(
        success_entry(
            PERSON_CREATE,
            AuditObjectType.PERSON,
            person.id,
            actor,
            consent_id=str(consent.id),
        )
    )
    await session.flush()
    return person


async def update_person(
    session: AsyncSession,
    person_id: uuid.UUID,
    *,
    expected_version: int,
    display_label: str,
    actor: Actor,
) -> Person:
    """Changes the label. Raises ChangeFailed; the caller commits."""
    person = await _locked_person(session, person_id)
    if person.version != expected_version:
        raise version_changed(person.version, "person")
    if person.display_label == display_label:
        return person  # nothing new: no version step, no audit entry
    person.display_label = display_label
    session.add(
        success_entry(
            PERSON_UPDATE,
            AuditObjectType.PERSON,
            person.id,
            actor,
            changed=["display_label"],
        )
    )
    await session.flush()
    return person


async def remove_person(
    session: AsyncSession,
    person_id: uuid.UUID,
    *,
    expected_version: int,
    actor: Actor,
    now: datetime,
) -> Person:
    """The deletion procedure (§8.8, ТЗ §10.3): the vectors and the label go,
    the person's valid consents are revoked, and the row stays as a
    tombstone, so audit entries still point to something.

    Raises ChangeFailed; the caller commits.
    """
    person = await _locked_person(session, person_id)
    if person.version != expected_version:
        raise version_changed(person.version, "person")
    consents = await _locked_consents(session, person.id)
    revoked = 0
    for consent in consents:
        if consent.status is ConsentStatus.VALID:
            consent.status = ConsentStatus.REVOKED
            consent.revoked_at = now
            revoked += 1
    person.status = PersonStatus.REMOVED
    person.removed_at = now
    person.display_label = None
    deleted = await _recompute_search(session, person, now=now, consents=consents)
    session.add(
        success_entry(
            PERSON_REMOVE,
            AuditObjectType.PERSON,
            person.id,
            actor,
            consents_revoked=revoked,
            vectors_deleted=deleted,
        )
    )
    await session.flush()
    return person


async def set_consent_status(
    session: AsyncSession,
    consent_id: uuid.UUID,
    *,
    expected_version: int,
    status: ConsentStatus,
    actor: Actor,
    now: datetime,
) -> Consent:
    """Revokes a consent or marks it expired (§8.8). The person's search and
    vectors follow at once (BE-FR-65).

    Raises ChangeFailed; the caller commits.
    """
    if status not in CLOSING_STATUSES:
        raise ChangeFailed(
            400, "STATUS_NOT_ALLOWED", "A consent can only be revoked or expired."
        )
    row = (
        await session.execute(select(Consent.person_id).where(Consent.id == consent_id))
    ).one_or_none()
    if row is None:
        raise not_found("Consent")
    # The person first (lock order), then the consent, read again under the
    # lock. A consent's person never changes once set, so reading it before
    # locking is safe.
    # A removed person's consents are all closed: the consent check below
    # then says so, rather than "person removed".
    person = (
        await _locked_person(session, row[0], removed_ok=True)
        if row[0] is not None
        else None
    )
    consent = await session.scalar(
        select(Consent)
        .where(Consent.id == consent_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if consent is None:
        raise not_found("Consent")
    # Also covers a consent given to a new person after the first read:
    # linking steps its version, so the client's copy is stale.
    if consent.version != expected_version:
        raise version_changed(consent.version, "consent")
    if consent.status is not ConsentStatus.VALID:
        raise ChangeFailed(
            409, "CONSENT_CLOSED", "The consent is already revoked or expired."
        )
    consent.status = status
    if status is ConsentStatus.REVOKED:
        consent.revoked_at = now
    deleted = 0
    if person is not None:
        deleted = await _recompute_search(session, person, now=now)
    session.add(
        success_entry(
            CONSENT_STATUS,
            AuditObjectType.CONSENT,
            consent.id,
            actor,
            status=status.value,
            person_id=str(person.id) if person is not None else None,
            search_enabled=person.search_enabled if person is not None else None,
            vectors_deleted=deleted if person is not None else None,
        )
    )
    await session.flush()
    return consent


async def add_embedding(
    session: AsyncSession,
    person_id: uuid.UUID,
    *,
    vector: Sequence[float],
    model_version: str,
    active_model_version: str,
    actor: Actor,
    now: datetime,
) -> FaceEmbedding:
    """Stores a face vector of a person who may be searched (BE-FR-67).

    Raises ChangeFailed; the caller commits. The vector is not in the audit
    entry, and the caller must not send it back.
    """
    # The person first: for a wrong id, a 404 says what to fix.
    person = await _locked_person(session, person_id)
    problem = vector_problem(vector)
    if problem is not None:
        raise ChangeFailed(400, "INVALID_EMBEDDING", problem)
    if model_version != active_model_version:
        # Vectors of two models cannot be compared (§11.6).
        raise ChangeFailed(
            409,
            "MODEL_VERSION_MISMATCH",
            "The vector was made by another face model than the Face DB uses.",
        )
    consents = await _locked_consents(session, person.id)
    # The consents, not the search_enabled flag: one past its end that the
    # sweep has not reached yet must not let a vector in. (The trigger
    # checks the flag.)
    if not any(
        allows_search(consent.status, consent.scope, consent.expires_at, now)
        for consent in consents
    ):
        raise ChangeFailed(
            409,
            "PERSON_NOT_SEARCHABLE",
            "The person has no consent that allows identification.",
        )
    embedding = FaceEmbedding(
        person_id=person.id, vector=list(vector), model_version=model_version
    )
    session.add(embedding)
    await session.flush()
    session.add(
        success_entry(
            EMBEDDING_ADD,
            AuditObjectType.PERSON,
            person.id,
            actor,
            embedding_id=str(embedding.id),
            model_version=model_version,
        )
    )
    await session.flush()
    return embedding


async def expire_consents(session: AsyncSession, *, now: datetime) -> SweepResult:
    """The expiry sweep (BE-FR-65): marks consents past their end expired,
    and their persons follow at once. One batch; `more` asks for the next.

    A person another transaction holds (an Administrator saving) is skipped,
    not waited for: the timer worker must not stall. A later sweep takes
    them. The caller commits.
    """
    due = (Consent.status == ConsentStatus.VALID) & (Consent.expires_at <= now)
    persons = list(
        await session.scalars(
            select(Person)
            .where(Person.id.in_(select(Consent.person_id).where(due)))
            .order_by(Person.id)
            .limit(SWEEP_BATCH)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
    )
    expired = 0
    for person in persons:
        consents = await _locked_consents(session, person.id)
        ended = [
            consent
            for consent in consents
            if consent.status is ConsentStatus.VALID and consent.expires_at <= now
        ]
        for consent in ended:
            consent.status = ConsentStatus.EXPIRED
        deleted = await _recompute_search(session, person, now=now, consents=consents)
        for index, consent in enumerate(ended):
            session.add(
                _expiry_entry(
                    consent,
                    person_id=str(person.id),
                    search_enabled=person.search_enabled,
                    # Once per person: added up, the entries must not count
                    # the same vectors twice.
                    vectors_deleted=deleted if index == 0 else None,
                )
            )
        expired += len(ended)
    unlinked = list(
        await session.scalars(
            select(Consent)
            .where(due, Consent.person_id.is_(None))
            .order_by(Consent.id)
            .limit(SWEEP_BATCH)
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        )
    )
    for consent in unlinked:
        consent.status = ConsentStatus.EXPIRED
        session.add(_expiry_entry(consent))
    await session.flush()
    return SweepResult(
        expired=expired + len(unlinked),
        more=len(persons) == SWEEP_BATCH or len(unlinked) == SWEEP_BATCH,
    )


def _expiry_entry(consent: Consent, **context: object) -> AuditEntry:
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action=CONSENT_EXPIRED,
        object_type=AuditObjectType.CONSENT,
        object_id=str(consent.id),
        result=AuditResult.SUCCESS,
        # Like the other timer-made entries; no request behind it.
        access_context=audit_context(None, trigger=Trigger.TIMER.value, **context),
    )


async def _locked_person(
    session: AsyncSession, person_id: uuid.UUID, *, removed_ok: bool = False
) -> Person:
    person = await session.scalar(
        select(Person)
        .where(Person.id == person_id)
        # Locked until commit: changes to one person run one after another,
        # and a new face vector (whose trigger holds this row) waits too.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if person is None:
        raise not_found("Person")
    if person.status is PersonStatus.REMOVED and not removed_ok:
        raise ChangeFailed(409, "PERSON_REMOVED", "The person was removed.")
    return person


async def _locked_consents(
    session: AsyncSession, person_id: uuid.UUID
) -> list[Consent]:
    return list(
        await session.scalars(
            select(Consent)
            .where(Consent.person_id == person_id)
            .order_by(Consent.id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
    )


async def _recompute_search(
    session: AsyncSession,
    person: Person,
    *,
    now: datetime,
    consents: list[Consent] | None = None,
) -> int:
    """Works out whether the person can be searched, and through which
    consent (the one that lasts longest). Deletes every vector of a person
    who can no longer be searched. Returns how many were deleted.

    The person row is updated before the vectors are deleted: a vector
    being added at the same time holds that row, so either this waits and
    then deletes it too, or the insert finds the person not searchable.
    """
    if consents is None:
        consents = await _locked_consents(session, person.id)
    usable = [
        consent
        for consent in consents
        if allows_search(consent.status, consent.scope, consent.expires_at, now)
    ]
    best = max(usable, key=lambda c: c.expires_at, default=None)
    searchable = best is not None and person.status is PersonStatus.ACTIVE
    person.search_enabled = searchable
    person.active_consent_id = best.id if searchable and best is not None else None
    await session.flush()
    if searchable:
        return 0
    deleted = await session.execute(
        delete(FaceEmbedding).where(FaceEmbedding.person_id == person.id)
    )
    return int(deleted.rowcount or 0)  # type: ignore[attr-defined]
