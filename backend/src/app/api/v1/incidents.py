"""The incident feed, card, history and escalations (SRS §8.4), and the
operator actions take, confirm, reject and close (§8.5).

The response models list exactly what may leave the server. Never included:
the camera's source address (it can hold a password, §8.3) or settings, the
clip's storage location (playback only via a signed link, §13.6), snapshot
references (identification, §11) and embeddings (§9.4).
"""

import functools
import uuid
from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.api.deps import SessionDep, require, save_refusal
from app.api.errors import ApiError, request_id_of, validation_error
from app.api.validators import StorableStr
from app.auth.permissions import Permission
from app.db.models import Escalation, Incident, User
from app.domain.identification import (
    IDENTIFIABLE_INCIDENT_STATUSES,
    IdentificationStatus,
)
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
)
from app.domain.state_machine import Action, allowed_actions
from app.services import incident_actions, incident_queries
from app.services.incident_actions import ActionFailed, ActionRequest
from app.services.incident_queries import (
    CameraRef,
    CardData,
    FeedFilters,
    FeedSort,
)
from app.services.paging import DEFAULT_LIMIT, MAX_LIMIT, InvalidCursor

router = APIRouter(prefix="/incidents", tags=["incidents"])


class IncidentCameraOut(BaseModel):
    """The camera an incident is on (the camera API has the full CameraOut)."""

    id: uuid.UUID
    code: str
    name: str


class IncidentZoneOut(BaseModel):
    """The zone an incident is in (the zones API has the full ZoneOut)."""

    id: uuid.UUID
    name: str


class ParticipantOut(BaseModel):
    id: uuid.UUID
    track_id: int
    confidence: float
    # [x1, y1, x2, y2] as fractions of the frame.
    bbox: list[float] | None
    # The identification state only; the result is read from the audited
    # identification endpoint. None: no face from ML, or the incident may
    # not be searched (a suspicion or a false alarm).
    identification_status: IdentificationStatus | None


class TimerOut(BaseModel):
    """A pending deadline: the card shows only timers still running."""

    kind: TimerKind
    deadline_at: datetime


class ClipOut(BaseModel):
    state: ClipRecordState
    start_at: datetime
    end_at: datetime


class IncidentSummary(BaseModel):
    """One row of the feed."""

    id: uuid.UUID
    incident_type: IncidentType
    severity: Severity
    status: IncidentStatus
    # SRS §8.4: suspicions are in the feed, but marked (they raise no alarm).
    suspected: bool
    occurred_at: datetime
    camera: IncidentCameraOut
    clip_state: ClipState
    # Grows with every change: lets the UI ignore an older copy later.
    version: int


class IncidentCard(IncidentSummary):
    """The card (BE-FR-21): the summary and more."""

    zone: IncidentZoneOut | None
    confidence: float | None
    participants: list[ParticipantOut]
    timers: list[TimerOut]
    clip: ClipOut | None
    measures: str | None
    # Why it was confirmed or rejected, in the operator's words (T6, T7).
    decision_note: str | None
    in_progress_at: datetime | None
    confirmed_at: datetime | None
    rejected_at: datetime | None
    closed_at: datetime | None
    # For this caller's role in this status (BE-FR-22). A hint for the UI:
    # every action is checked again on the server.
    allowed_actions: list[Action]


class FeedPage(BaseModel):
    items: list[IncidentSummary]
    # Pass it back to get the next page; None: this was the last one.
    next_cursor: str | None


class HistoryEntry(BaseModel):
    at: datetime
    # None: the incident was created.
    from_status: IncidentStatus | None
    to_status: IncidentStatus
    # None: the system (an ML event or a timer).
    actor_role: Role | None


class EscalationOut(BaseModel):
    level: int
    raised_at: datetime
    # The Head of Security who saw it first, and when; None: not seen yet.
    acknowledged_by: uuid.UUID | None
    acknowledged_at: datetime | None


# Endpoints. Every one needs a permission (default deny, SRS §14.2); the
# check runs before the incident is looked up, so a role that may not see
# incidents learns nothing, not even whether one exists.

ViewIncidents = Annotated[User, Depends(require(Permission.INCIDENTS_VIEW))]
ViewEscalations = Annotated[User, Depends(require(Permission.ESCALATIONS_VIEW))]


@router.get("")
async def feed(
    session: SessionDep,
    user: ViewIncidents,
    status: Annotated[list[IncidentStatus] | None, Query()] = None,
    incident_type: Annotated[list[IncidentType] | None, Query()] = None,
    camera_id: uuid.UUID | None = None,
    # "from" is a Python keyword, so the parameter has another name.
    occurred_from: Annotated[AwareDatetime | None, Query(alias="from")] = None,
    occurred_to: Annotated[AwareDatetime | None, Query(alias="to")] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
    sort: FeedSort = FeedSort.SEVERITY,
) -> FeedPage:
    """The feed: Critical first, then newest first (BE-FR-20).

    sort=newest: newest first, whatever the severity. A cursor is good only
    for the order it came from; with the other one it is a validation error.
    """
    filters = FeedFilters(
        statuses=frozenset(status) if status else None,
        incident_types=frozenset(incident_type) if incident_type else None,
        camera_id=camera_id,
        occurred_from=occurred_from,
        occurred_to=occurred_to,
    )
    try:
        page = await incident_queries.feed(
            session, filters, limit=limit, cursor=cursor, sort=sort
        )
    except InvalidCursor:
        raise validation_error(["query.cursor"]) from None
    return FeedPage(
        items=[_summary(row.incident, row.camera) for row in page.rows],
        next_cursor=page.next_cursor,
    )


@router.get("/{incident_id}")
async def incident_card(
    incident_id: uuid.UUID, session: SessionDep, user: ViewIncidents
) -> IncidentCard:
    found = await incident_queries.card(session, incident_id)
    if found is None:
        raise _not_found()
    return _card(found, user)


@router.get("/{incident_id}/history")
async def incident_history(
    incident_id: uuid.UUID, session: SessionDep, user: ViewIncidents
) -> list[HistoryEntry]:
    if not await incident_queries.exists(session, incident_id):
        raise _not_found()
    return [
        HistoryEntry(
            at=change.at,
            from_status=change.from_status,
            to_status=change.to_status,
            actor_role=change.actor_role,
        )
        for change in await incident_queries.history(session, incident_id)
    ]


@router.get("/{incident_id}/escalations")
async def incident_escalations(
    incident_id: uuid.UUID, session: SessionDep, user: ViewEscalations
) -> list[EscalationOut]:
    if not await incident_queries.exists(session, incident_id):
        raise _not_found()
    return [
        _escalation_out(escalation)
        for escalation in await incident_queries.escalations(session, incident_id)
    ]


@router.post("/{incident_id}/escalations/acknowledge")
async def acknowledge_escalations(
    incident_id: uuid.UUID,
    request: Request,
    session: SessionDep,
    user: Annotated[User, Depends(require(Permission.ESCALATIONS_ACKNOWLEDGE))],
) -> list[EscalationOut]:
    """The Head of Security saw the escalation (proposed). Doing it again is
    fine: the answer shows who saw it first. The status does not change."""
    # Read before a rollback, which expires the loaded user.
    actor_id, actor_role = user.id, user.role
    request_id = request_id_of(request)
    try:
        escalations = await incident_actions.acknowledge_escalations(
            session,
            incident_id,
            actor_id=actor_id,
            actor_role=actor_role,
            now=datetime.now(UTC),
            request_id=request_id,
        )
    except ActionFailed as failure:
        await save_refusal(
            session,
            # partial: captures `failure` now (see _act).
            functools.partial(
                incident_actions.acknowledge_failed_entry,
                incident_id=incident_id,
                failure=failure,
                actor_id=actor_id,
                actor_role=actor_role,
                request_id=request_id,
            ),
            what="failed acknowledgement",
            context=f"incident={incident_id} code={failure.code}",
        )
        details = (
            {"current_status": failure.current.value}
            if failure.current is not None
            else None
        )
        raise ApiError(failure.status, failure.code, failure.message, details) from None
    # Built before the commit, which expires the loaded rows.
    answer = [_escalation_out(escalation) for escalation in escalations]
    await session.commit()
    return answer


def _escalation_out(escalation: Escalation) -> EscalationOut:
    return EscalationOut(
        level=escalation.level,
        raised_at=escalation.raised_at,
        acknowledged_by=escalation.acknowledged_by,
        acknowledged_at=escalation.acknowledged_at,
    )


def _not_found() -> ApiError:
    return ApiError(404, "NOT_FOUND", "Incident not found.")


def _summary(incident: Incident, camera: CameraRef) -> IncidentSummary:
    return IncidentSummary(**_summary_fields(incident, camera))


def _summary_fields(incident: Incident, camera: CameraRef) -> dict[str, object]:
    return {
        "id": incident.id,
        "incident_type": incident.incident_type,
        "severity": incident.severity,
        "status": incident.status,
        "suspected": incident.status is IncidentStatus.SUSPECTED,
        "occurred_at": incident.occurred_at,
        "camera": IncidentCameraOut(id=camera.id, code=camera.code, name=camera.name),
        "clip_state": incident.clip_state,
        "version": incident.version,
    }


def _card(found: CardData, user: User) -> IncidentCard:
    incident = found.incident
    identifiable = incident.status in IDENTIFIABLE_INCIDENT_STATUSES
    return IncidentCard(
        **_summary_fields(incident, found.camera),
        zone=IncidentZoneOut(id=found.zone.id, name=found.zone.name)
        if found.zone
        else None,
        confidence=incident.confidence,
        participants=[
            ParticipantOut(
                id=participant.id,
                track_id=participant.track_id,
                confidence=participant.confidence,
                bbox=participant.bbox,
                identification_status=(
                    found.identification_statuses.get(participant.id)
                    if identifiable
                    else None
                ),
            )
            for participant in found.participants
        ],
        timers=[
            TimerOut(kind=timer.kind, deadline_at=timer.deadline_at)
            for timer in found.pending_timers
        ],
        clip=(
            ClipOut(
                state=found.clip.state,
                start_at=found.clip.start_at,
                end_at=found.clip.end_at,
            )
            if found.clip is not None
            else None
        ),
        measures=incident.measures,
        decision_note=incident.decision_note,
        in_progress_at=incident.in_progress_at,
        confirmed_at=incident.confirmed_at,
        rejected_at=incident.rejected_at,
        closed_at=incident.closed_at,
        # Sorted: a set has no order, and the answer must not change between
        # calls.
        allowed_actions=sorted(
            allowed_actions(user.role, incident.status, incident.incident_type)
        ),
    )


# Actions (SRS §8.5). Each body carries the status the client saw: a
# different stored status gives 409 STATUS_CHANGED instead of overwriting
# what someone else just did (§8.1).

# Enough for a description; a limit, so a huge body cannot fill the table.
MAX_TEXT = 4000


Text = Annotated[StorableStr, Field(max_length=MAX_TEXT)] | None


class _ActionBody(BaseModel):
    # A field under the wrong name (e.g. "reason" sent to /confirm) is a
    # 400, not silently dropped with the operator's words in it.
    model_config = ConfigDict(extra="forbid")

    expected_status: IncidentStatus


class TakeRequest(_ActionBody):
    pass


class ConfirmRequest(_ActionBody):
    note: Text = None


class RejectRequest(_ActionBody):
    # Required, but checked by the service, so a missing reason is audited
    # as a failed attempt like a missing measure (REASON_REQUIRED).
    reason: Text = None


class CloseRequest(_ActionBody):
    # Missing or blank gives 400 MEASURES_REQUIRED (SRS §8.5), not a plain
    # validation error, and the attempt is audited.
    measures: Text = None


@router.post("/{incident_id}/take")
async def take(
    incident_id: uuid.UUID,
    body: TakeRequest,
    request: Request,
    session: SessionDep,
    user: Annotated[User, Depends(require(Permission.INCIDENT_TAKE))],
) -> IncidentCard:
    """T5: the operator takes it into work; the escalation stops."""
    action = ActionRequest(Action.TAKE_INTO_WORK, body.expected_status)
    return await _act(incident_id, action, request, session, user)


@router.post("/{incident_id}/confirm")
async def confirm(
    incident_id: uuid.UUID,
    body: ConfirmRequest,
    request: Request,
    session: SessionDep,
    user: Annotated[User, Depends(require(Permission.INCIDENT_CONFIRM))],
) -> IncidentCard:
    """T6: a real incident."""
    action = ActionRequest(Action.CONFIRM, body.expected_status, body.note)
    return await _act(incident_id, action, request, session, user)


@router.post("/{incident_id}/reject")
async def reject(
    incident_id: uuid.UUID,
    body: RejectRequest,
    request: Request,
    session: SessionDep,
    user: Annotated[User, Depends(require(Permission.INCIDENT_REJECT))],
) -> IncidentCard:
    """T7: a false alarm, with the reason."""
    action = ActionRequest(Action.REJECT, body.expected_status, body.reason)
    return await _act(incident_id, action, request, session, user)


@router.post("/{incident_id}/close")
async def close(
    incident_id: uuid.UUID,
    body: CloseRequest,
    request: Request,
    session: SessionDep,
    user: Annotated[User, Depends(require(Permission.INCIDENT_CLOSE))],
) -> IncidentCard:
    """T8: the Head of Security closes it, with the measures taken."""
    action = ActionRequest(Action.CLOSE, body.expected_status, body.measures)
    return await _act(incident_id, action, request, session, user)


async def _act(
    incident_id: uuid.UUID,
    action: ActionRequest,
    request: Request,
    session: SessionDep,
    user: User,
) -> IncidentCard:
    # Read before a rollback, which expires the loaded user.
    actor_id, actor_role = user.id, user.role
    request_id = request_id_of(request)
    try:
        await incident_actions.perform(
            session,
            incident_id,
            action,
            actor_id=actor_id,
            actor_role=actor_role,
            now=datetime.now(UTC),
            request_id=request_id,
        )
    except ActionFailed as failure:
        await save_refusal(
            session,
            # partial, not a lambda: it captures `failure` now. Python deletes
            # an `except ... as` name when the block ends.
            functools.partial(
                incident_actions.failed_entry,
                incident_id=incident_id,
                request=action,
                failure=failure,
                actor_id=actor_id,
                actor_role=actor_role,
                request_id=request_id,
            ),
            what="failed attempt",
            context=f"incident={incident_id} code={failure.code}",
        )
        details = (
            {"current_status": failure.current.value}
            if failure.current is not None
            else None
        )
        raise ApiError(failure.status, failure.code, failure.message, details) from None
    await session.commit()
    found = await incident_queries.card(session, incident_id)
    if found is None:  # deleted right after the commit: not in this system
        raise _not_found()
    return _card(found, user)
