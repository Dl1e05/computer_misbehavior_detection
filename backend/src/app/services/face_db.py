"""Managing the Face DB: consents and persons (SRS §8.8, §11.8; rows 17-20).

The rule everything here keeps: a person can be searched only while one of
their consents allows it (BE-FR-39, ТЗ §10.3). So after every change to a
person or a consent, the person's search_enabled and active_consent_id are
worked out again in the same transaction, and a person who can no longer
be searched loses every face vector at once (BE-FR-65).

The consent comes first: a consent is created unlinked, and a person is
created with it, so no person ever exists without one. Later consents of
that person are created with its id.

Lock order: the person, then its consents. Nothing here commits; the
caller does. Audit entries name what changed, never a label or a consent's
text: those are personal data.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Consent, FaceEmbedding, Person
from app.domain.audit import AuditObjectType
from app.domain.face import ConsentStatus, PersonStatus, allows_search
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

# The statuses a consent may be set to by hand (§8.8); both are final.
CLOSING_STATUSES = frozenset({ConsentStatus.REVOKED, ConsentStatus.EXPIRED})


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
    if new.granted_at > now:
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
    person = await _locked_person(session, row[0]) if row[0] is not None else None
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


async def _locked_person(session: AsyncSession, person_id: uuid.UUID) -> Person:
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
    if person.status is PersonStatus.REMOVED:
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
