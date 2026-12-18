"""Identification results and the Head of Security's decisions (SRS §8.7).

There is no endpoint that starts a search: the system does, after the
incident is confirmed (§10 row 13). Every read and decision is audited
(BE-FR-47). The Administrator gets 403 everywhere here, audited (BE-FR-71,
T-AC-01).

Never in a response: a face vector, a snapshot reference, or another
person than the one candidate. A candidate is labelled by its status: it
is not an established identity until confirmed (BE-FR-45).
"""

import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict

from app.api.changes import actor_of, refuse
from app.api.deps import SessionDep, require
from app.api.rate_limits import IdentificationLimit
from app.auth.permissions import Permission, has_permission
from app.db.models import User
from app.domain.audit import AuditObjectType
from app.domain.identification import IdentificationStatus
from app.services import identification_access
from app.services.changes import ChangeFailed
from app.services.identification_access import IdentificationView

router = APIRouter(tags=["identification"])

ViewCandidate = Annotated[User, Depends(require(Permission.CANDIDATE_VIEW))]
ViewHistory = Annotated[User, Depends(require(Permission.IDENTIFICATION_HISTORY_VIEW))]
ConfirmIdentification = Annotated[
    User, Depends(require(Permission.IDENTIFICATION_CONFIRM))
]
RejectCandidate = Annotated[User, Depends(require(Permission.IDENTIFICATION_REJECT))]


class CandidateOut(BaseModel):
    """A person from the Face DB that the face resembles; not an identity."""

    person_id: uuid.UUID
    # None once withdrawn.
    display_label: str | None
    # Similarity (1 - cosine distance), compared with a threshold. Not an
    # accuracy figure and never to be shown as a percentage (§11.4).
    score: float
    # Their consent no longer allows identification: who it was is not
    # shown, and they cannot be confirmed (§11.8).
    withdrawn: bool


class IdentificationOut(BaseModel):
    id: uuid.UUID
    incident_id: uuid.UUID
    participant_id: uuid.UUID
    status: IdentificationStatus
    # A search will (still) run: pending, or database_unavailable with a
    # retry to come. False with pending: it was never run (the incident was
    # dismissed first).
    search_running: bool
    candidate: CandidateOut | None
    # ambiguous only: how many persons were too close to tell apart. No
    # names, no order (R3).
    close_matches: int | None
    # The Head of Security's decision; shown to the Head of Security only.
    decided_by: uuid.UUID | None
    decided_at: datetime | None
    version: int


class CandidateDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # The candidate the caller saw: 409 CANDIDATE_CHANGED if it is not the
    # current one.
    candidate_id: uuid.UUID


@router.get("/incidents/{incident_id}/participants/{participant_id}/identification")
async def participant_identification(
    incident_id: uuid.UUID,
    participant_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    user: ViewCandidate,
    _limited: IdentificationLimit,
) -> IdentificationOut:
    """The current result for one participant (§10 row 12). Each call is
    audited; the state comes with 200 even when the Face DB is down."""
    actor = actor_of(user, request)
    try:
        view = await identification_access.participant_identification(
            session,
            incident_id,
            participant_id,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action="identification.view",
            object_type=AuditObjectType.IDENTIFICATION,
            object_id=None,
            actor=actor,
            incident_id=str(incident_id),
            participant_id=str(participant_id),
        ) from None
    answer = _out(view, user)
    await session.commit()
    return answer


@router.get("/incidents/{incident_id}/identifications")
async def incident_identifications(
    incident_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    user: ViewHistory,
    _limited: IdentificationLimit,
) -> list[IdentificationOut]:
    """Every identification of the incident, decisions included (§10 row
    16): the Head of Security only. Audited."""
    actor = actor_of(user, request)
    try:
        views = await identification_access.incident_identifications(
            session, incident_id, actor=actor, now=datetime.now(UTC)
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action="identification.history_view",
            object_type=AuditObjectType.IDENTIFICATION,
            object_id=None,
            actor=actor,
            incident_id=str(incident_id),
        ) from None
    answer = [_out(view, user) for view in views]
    await session.commit()
    return answer


@router.post("/identifications/{identification_id}/confirm")
async def confirm_identification(
    identification_id: uuid.UUID,
    body: CandidateDecision,
    request: Request,
    session: SessionDep,
    user: ConfirmIdentification,
    _limited: IdentificationLimit,
) -> IdentificationOut:
    """The Head of Security confirms the candidate (BE-FR-44). Nothing else
    happens because of it (BE-FR-46)."""
    return await _decide(identification_id, body, request, session, user, True)


@router.post("/identifications/{identification_id}/reject")
async def reject_candidate(
    identification_id: uuid.UUID,
    body: CandidateDecision,
    request: Request,
    session: SessionDep,
    user: RejectCandidate,
    _limited: IdentificationLimit,
) -> IdentificationOut:
    """The Head of Security dismisses the candidate (proposed). The record
    stays, so the same wrong match can be recognised later."""
    return await _decide(identification_id, body, request, session, user, False)


async def _decide(
    identification_id: uuid.UUID,
    body: CandidateDecision,
    request: Request,
    session: SessionDep,
    user: User,
    confirm: bool,
) -> IdentificationOut:
    actor = actor_of(user, request)
    try:
        view = await identification_access.decide_candidate(
            session,
            identification_id,
            confirm=confirm,
            candidate_id=body.candidate_id,
            actor=actor,
            now=datetime.now(UTC),
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action="identification.confirm" if confirm else "identification.reject",
            object_type=AuditObjectType.IDENTIFICATION,
            object_id=identification_id,
            actor=actor,
            candidate_id=str(body.candidate_id),
        ) from None
    await session.flush()
    answer = _out(view, user)
    await session.commit()
    return answer


def _out(view: IdentificationView, user: User) -> IdentificationOut:
    identification = view.identification
    # The Operator sees the candidate while it awaits a decision, not the
    # decided identity or who decided (§11.5, OQ-21 default).
    sees_decisions = has_permission(user.role, Permission.IDENTIFICATION_HISTORY_VIEW)
    show_candidate = (
        sees_decisions
        or identification.status is IdentificationStatus.CANDIDATE_PRESENTED
    )
    candidate = view.candidate if show_candidate else None
    return IdentificationOut(
        id=identification.id,
        incident_id=identification.incident_id,
        participant_id=identification.participant_id,
        status=identification.status,
        search_running=identification.next_attempt_at is not None,
        candidate=(
            CandidateOut(
                person_id=candidate.person_id,
                display_label=candidate.display_label,
                score=candidate.score,
                withdrawn=candidate.withdrawn,
            )
            if candidate is not None
            else None
        ),
        close_matches=identification.close_matches,
        decided_by=identification.decided_by if sees_decisions else None,
        decided_at=identification.decided_at if sees_decisions else None,
        version=identification.version,
    )
