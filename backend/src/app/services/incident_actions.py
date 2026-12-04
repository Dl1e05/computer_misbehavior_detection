"""Operator actions on an incident: take, confirm, reject, close (§8.5).

One action is one transaction: the status, its time, the text, the
cancelled escalation timer and the audit entry are saved together or not at
all (BE-FR-14). Nothing here commits; the caller does.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Incident, Timer
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.incident import IncidentStatus, Role, TimerKind, TimerState
from app.domain.state_machine import (
    ACTION_TARGET,
    ROLE_ACTOR,
    Action,
    TransitionResult,
    check_transition,
)

# The time each status is entered at (SRS §12.2).
_ENTERED_AT = {
    IncidentStatus.IN_PROGRESS: "in_progress_at",
    IncidentStatus.CONFIRMED: "confirmed_at",
    IncidentStatus.FALSE_ALARM: "rejected_at",
    IncidentStatus.CLOSED: "closed_at",
}

# Actions that need text, and the code when it is missing: measures on
# closing (SRS §5.7, I7); a reason for a false alarm (§8.5, proposed).
_REQUIRED_TEXT = {
    Action.CLOSE: "MEASURES_REQUIRED",
    Action.REJECT: "REASON_REQUIRED",
}


class ActionFailed(Exception):
    """The action was refused; nothing was changed.

    `current` is the incident's status when it exists, so the caller can
    audit the attempt and tell the client what the status really is.
    """

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        current: IncidentStatus | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.current = current


@dataclass(frozen=True)
class ActionRequest:
    action: Action
    # The status the client saw: a different one means someone else acted
    # first (SRS §8.1).
    expected_status: IncidentStatus
    # The note (confirm), reason (reject) or measures (close).
    text: str | None = None


async def perform(
    session: AsyncSession,
    incident_id: uuid.UUID,
    request: ActionRequest,
    *,
    actor_id: uuid.UUID,
    actor_role: Role,
    now: datetime,
    request_id: str | None,
) -> Incident:
    """Applies the action, or raises ActionFailed. The caller commits."""
    incident = await session.scalar(
        select(Incident)
        .where(Incident.id == incident_id)
        # Locked until commit: of two clicks at the same moment, the second
        # waits here and then finds the status changed. Lock order as
        # everywhere: the incident first, then its timers.
        .with_for_update()
        # Read the locked row, not an older copy the session may hold.
        .execution_options(populate_existing=True)
    )
    if incident is None:
        raise ActionFailed(404, "NOT_FOUND", "Incident not found.")
    current = incident.status
    target = ACTION_TARGET[request.action]
    if current != request.expected_status:
        raise ActionFailed(
            409, "STATUS_CHANGED", "Incident status has changed.", current=current
        )
    _check_allowed(current, target, actor_role, incident, request.action)
    text = (request.text or "").strip()
    if request.action in _REQUIRED_TEXT and not text:
        raise ActionFailed(
            400,
            _REQUIRED_TEXT[request.action],
            "This action needs a text.",
            current=current,
        )

    incident.status = target
    setattr(incident, _ENTERED_AT[target], now)
    if request.action is Action.CLOSE:
        incident.measures = text
    elif request.action in (Action.CONFIRM, Action.REJECT):
        incident.decision_note = text or None
    if current is IncidentStatus.NEW:
        await _stop_escalation(session, incident.id)
    session.add(
        AuditEntry(
            actor_id=actor_id,
            actor_role=actor_role,
            action="incident.transition",
            object_type=AuditObjectType.INCIDENT,
            object_id=str(incident.id),
            result=AuditResult.SUCCESS,
            access_context=audit_context(
                request_id,
                trigger=actor_role.value,
                from_status=current.value,
                to_status=target.value,
            ),
        )
    )
    await session.flush()
    return incident


def _check_allowed(
    current: IncidentStatus,
    target: IncidentStatus,
    actor_role: Role,
    incident: Incident,
    action: Action,
) -> None:
    actor = ROLE_ACTOR.get(actor_role)
    result = (
        check_transition(current, target, actor, incident.incident_type)
        if actor is not None
        else TransitionResult.FORBIDDEN
    )
    if result is TransitionResult.FORBIDDEN:
        # The endpoint's permission check should have stopped this already.
        raise ActionFailed(
            403, "FORBIDDEN", "Not allowed for your role.", current=current
        )
    if result is not TransitionResult.ALLOWED:
        raise ActionFailed(
            409,
            "INVALID_TRANSITION",
            f"Incident cannot be {action.value} from {current.value}.",
            current=current,
        )


async def _stop_escalation(session: AsyncSession, incident_id: uuid.UUID) -> None:
    # T5: the operator took it, so no escalation (BE-FR-26). The timer
    # worker skips a timer that is no longer PENDING.
    await session.execute(
        update(Timer)
        .where(
            Timer.incident_id == incident_id,
            Timer.kind == TimerKind.ESCALATION,
            Timer.state == TimerState.PENDING,
        )
        .values(state=TimerState.CANCELLED, version=Timer.version + 1)
    )


def failed_entry(
    *,
    incident_id: uuid.UUID,
    request: ActionRequest,
    failure: ActionFailed,
    actor_id: uuid.UUID,
    actor_role: Role,
    request_id: str | None,
) -> AuditEntry:
    """The audit entry of a refused action (BE-FR-18, SRS §5.5): who, what,
    the status found and the one asked for, and why."""
    return AuditEntry(
        actor_id=actor_id,
        actor_role=actor_role,
        action="incident.transition",
        object_type=AuditObjectType.INCIDENT,
        object_id=str(incident_id),
        result=AuditResult.FAILED,
        reason=failure.code,
        access_context=audit_context(
            request_id,
            trigger=actor_role.value,
            from_status=failure.current.value if failure.current else None,
            to_status=ACTION_TARGET[request.action].value,
            expected_status=request.expected_status.value,
        ),
    )
