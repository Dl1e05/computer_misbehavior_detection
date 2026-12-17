"""Reading identification results and deciding on candidates (SRS §8.7, §11.5).

Every read and every decision writes an audit entry in the same transaction
(BE-FR-47); a refused one writes its own entry instead (the caller saves
it). The Administrator never gets here: the endpoints need permissions the
role does not have (BE-FR-71).

A candidate is shown only while a consent still allows searching for them:
once it is revoked or has ended, the result says "withdrawn" and leaves out
who it was (§11.8). Confirming such a candidate is refused.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AuditEntry,
    Consent,
    Identification,
    Incident,
    Participant,
    Person,
)
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.face import allows_search
from app.domain.identification import (
    IDENTIFIABLE_INCIDENT_STATUSES,
    IdentificationStatus,
)
from app.services.changes import Actor, ChangeFailed, not_found, success_entry
from app.services.realtime import announce_identification


@dataclass(frozen=True)
class CandidateView:
    person_id: uuid.UUID
    # None once withdrawn.
    display_label: str | None
    # Similarity, not an accuracy figure (§11.4).
    score: float
    # No consent allows searching for them any more.
    withdrawn: bool


@dataclass(frozen=True)
class IdentificationView:
    identification: Identification
    candidate: CandidateView | None


def not_allowed() -> ChangeFailed:
    # P1-P3 (§11.1): a suspicion, a false alarm, or another incident's
    # participant. A denial, not a failed rule (BE-FR-72).
    return ChangeFailed(
        409,
        "IDENTIFICATION_NOT_ALLOWED",
        "Identification is not allowed for this participant.",
        denied=True,
    )


async def participant_identification(
    session: AsyncSession,
    incident_id: uuid.UUID,
    participant_id: uuid.UUID,
    *,
    actor: Actor,
    now: datetime,
) -> IdentificationView:
    """The current result for one participant (§8.7 row 2). Audited."""
    incident = await session.get(Incident, incident_id)
    if incident is None:
        raise not_found("Incident")
    participant = await session.get(Participant, participant_id)
    if participant is None:
        raise not_found("Participant")
    if (
        participant.incident_id != incident.id
        or incident.status not in IDENTIFIABLE_INCIDENT_STATUSES
    ):
        raise not_allowed()
    identification = await session.scalar(
        select(Identification).where(Identification.participant_id == participant_id)
    )
    if identification is None:
        # No face message for this participant (yet).
        raise not_found("Identification")
    view = IdentificationView(
        identification, await _candidate(session, identification, now)
    )
    session.add(
        success_entry(
            "identification.view",
            AuditObjectType.IDENTIFICATION,
            identification.id,
            actor,
            incident_id=str(incident_id),
            participant_id=str(participant_id),
            status=identification.status.value,
        )
    )
    await session.flush()
    return view


async def incident_identifications(
    session: AsyncSession,
    incident_id: uuid.UUID,
    *,
    actor: Actor,
    now: datetime,
) -> list[IdentificationView]:
    """Every identification of the incident, decided ones too (§10 row 16).

    For any status of the incident: the history stays readable after a
    false alarm. Audited as one entry naming what was shown.
    """
    if await session.get(Incident, incident_id) is None:
        raise not_found("Incident")
    identifications = (
        await session.scalars(
            select(Identification)
            .where(Identification.incident_id == incident_id)
            .order_by(Identification.created_at, Identification.id)
        )
    ).all()
    views = [
        IdentificationView(row, await _candidate(session, row, now))
        for row in identifications
    ]
    # An identification entry (seen by the Head of Security only, §10 row
    # 23) about several of them: so no object id, the ids are listed.
    session.add(
        AuditEntry(
            actor_id=actor.id,
            actor_role=actor.role,
            action="identification.history_view",
            object_type=AuditObjectType.IDENTIFICATION,
            object_id=None,
            result=AuditResult.SUCCESS,
            access_context=audit_context(
                actor.request_id,
                incident_id=str(incident_id),
                identification_ids=[str(row.id) for row in identifications],
            ),
        )
    )
    await session.flush()
    return views


async def decide_candidate(
    session: AsyncSession,
    identification_id: uuid.UUID,
    *,
    confirm: bool,
    candidate_id: uuid.UUID,
    actor: Actor,
    now: datetime,
) -> IdentificationView:
    """The Head of Security confirms or rejects a presented candidate.

    A confirmed identity is a human decision and triggers nothing
    (BE-FR-46). candidate_id is the person the caller saw: if the result is
    no longer that one, nothing is decided.
    """
    identification = await session.scalar(
        select(Identification)
        .where(Identification.id == identification_id)
        .with_for_update()
    )
    if identification is None:
        raise not_found("Identification")
    # FOR SHARE: a false alarm saved at the same time waits for this
    # decision, or this decision sees it (P2).
    incident_status = await session.scalar(
        select(Incident.status)
        .where(Incident.id == identification.incident_id)
        .with_for_update(read=True)
    )
    if incident_status not in IDENTIFIABLE_INCIDENT_STATUSES:
        raise not_allowed()
    if identification.status is not IdentificationStatus.CANDIDATE_PRESENTED:
        raise ChangeFailed(
            409,
            "INVALID_TRANSITION",
            "Only a presented candidate can be confirmed or rejected.",
        )
    if identification.candidate_person_id != candidate_id:
        raise ChangeFailed(
            409, "CANDIDATE_CHANGED", "The candidate is not the one shown."
        )
    # FOR SHARE: a revocation waits until this decision is saved, so the
    # consent cannot end between the check and the confirmation.
    candidate = await _candidate(session, identification, now, lock=True)
    if confirm and candidate is not None and candidate.withdrawn:
        raise ChangeFailed(
            409,
            "CANDIDATE_WITHDRAWN",
            "The candidate's consent no longer allows identification.",
        )

    identification.status = (
        IdentificationStatus.CONFIRMED if confirm else IdentificationStatus.REJECTED
    )
    identification.decided_by = actor.id
    identification.decided_at = now
    session.add(
        success_entry(
            "identification.confirm" if confirm else "identification.reject",
            AuditObjectType.IDENTIFICATION,
            identification.id,
            actor,
            incident_id=str(identification.incident_id),
            participant_id=str(identification.participant_id),
            # So the same wrong candidate can be found again (§11.5).
            candidate_id=str(candidate_id),
        )
    )
    await announce_identification(session, identification)
    return IdentificationView(identification, candidate)


async def _candidate(
    session: AsyncSession,
    identification: Identification,
    now: datetime,
    *,
    lock: bool = False,
) -> CandidateView | None:
    if identification.candidate_person_id is None or identification.score is None:
        return None
    statement = (
        select(Person, Consent)
        .outerjoin(Consent, Consent.id == Person.active_consent_id)
        .where(Person.id == identification.candidate_person_id)
    )
    if lock:
        statement = statement.with_for_update(read=True, of=Person)
    person, consent = (await session.execute(statement)).one()
    # The same test as the search (§11.8), at the time of reading.
    searchable = (
        person.search_enabled
        and consent is not None
        and consent.person_id == person.id
        and allows_search(consent.status, consent.scope, consent.expires_at, now)
    )
    return CandidateView(
        person_id=person.id,
        display_label=person.display_label if searchable else None,
        score=identification.score,
        withdrawn=not searchable,
    )
