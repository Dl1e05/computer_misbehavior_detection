import uuid
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Incident, Timer
from app.domain.audit import AuditResult
from app.domain.incident import (
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
    TimerState,
)
from app.domain.state_machine import Action
from app.services.incident_actions import (
    ActionFailed,
    ActionRequest,
    failed_entry,
    perform,
)

NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
OPERATOR = uuid.uuid4()
HEAD = uuid.uuid4()


@pytest.fixture
def make(db_session: AsyncSession, camera_id: uuid.UUID) -> Any:
    async def create(status: IncidentStatus) -> Incident:
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=status,
            camera_id=camera_id,
            occurred_at=NOW,
            created_received_at=NOW,
            model_version="test-model-1",
        )
        db_session.add(incident)
        await db_session.flush()
        return incident

    return create


async def act(
    session: AsyncSession,
    incident: Incident | uuid.UUID,
    action: Action,
    expected: IncidentStatus,
    text: str | None = None,
    *,
    role: Role = Role.OPERATOR,
) -> Incident:
    incident_id = incident if isinstance(incident, uuid.UUID) else incident.id
    return await perform(
        session,
        incident_id,
        ActionRequest(action=action, expected_status=expected, text=text),
        actor_id=HEAD if role is Role.HEAD_OF_SECURITY else OPERATOR,
        actor_role=role,
        now=NOW,
        request_id="req-1",
    )


async def refused(session: AsyncSession, *args: Any, **kwargs: Any) -> ActionFailed:
    with pytest.raises(ActionFailed) as failed:
        await act(session, *args, **kwargs)
    return failed.value


async def fresh(session: AsyncSession, incident: Incident) -> Incident:
    await session.refresh(incident)
    return incident


async def audit(session: AsyncSession) -> list[AuditEntry]:
    return list(await session.scalars(select(AuditEntry).order_by(AuditEntry.id)))


# The four actions


async def test_take_starts_work_and_stops_the_escalation(
    db_session: AsyncSession, make: Any
) -> None:
    incident = await make(IncidentStatus.NEW)
    escalation = Timer(
        incident_id=incident.id, kind=TimerKind.ESCALATION, deadline_at=NOW
    )
    db_session.add(escalation)
    await db_session.flush()

    taken = await act(db_session, incident, Action.TAKE_INTO_WORK, IncidentStatus.NEW)

    assert taken.status is IncidentStatus.IN_PROGRESS
    assert taken.in_progress_at == NOW
    await db_session.refresh(escalation)
    assert escalation.state is TimerState.CANCELLED
    (entry,) = await audit(db_session)
    assert (entry.action, entry.result) == ("incident.transition", AuditResult.SUCCESS)
    assert (entry.actor_id, entry.actor_role) == (OPERATOR, Role.OPERATOR)
    assert entry.access_context == {
        "request_id": "req-1",
        "trigger": "OPERATOR",
        "from_status": "NEW",
        "to_status": "IN_PROGRESS",
    }


async def test_confirm_keeps_an_optional_note(
    db_session: AsyncSession, make: Any
) -> None:
    with_note = await make(IncidentStatus.IN_PROGRESS)
    without = await make(IncidentStatus.IN_PROGRESS)

    await act(
        db_session, with_note, Action.CONFIRM, IncidentStatus.IN_PROGRESS, " Real. "
    )
    await act(db_session, without, Action.CONFIRM, IncidentStatus.IN_PROGRESS, "  ")

    assert (await fresh(db_session, with_note)).decision_note == "Real."
    assert (await fresh(db_session, without)).decision_note is None
    assert without.status is IncidentStatus.CONFIRMED
    assert without.confirmed_at == NOW


async def test_reject_needs_a_reason(db_session: AsyncSession, make: Any) -> None:
    incident = await make(IncidentStatus.IN_PROGRESS)

    for text in (None, "", "   "):
        failure = await refused(
            db_session, incident, Action.REJECT, IncidentStatus.IN_PROGRESS, text
        )
        assert (failure.status, failure.code) == (400, "REASON_REQUIRED")

    rejected = await act(
        db_session, incident, Action.REJECT, IncidentStatus.IN_PROGRESS, "A cat."
    )
    assert rejected.status is IncidentStatus.FALSE_ALARM
    assert rejected.rejected_at == NOW
    assert rejected.decision_note == "A cat."


@pytest.mark.acceptance("T-INC-05")
async def test_close_needs_measures(db_session: AsyncSession, make: Any) -> None:
    incident = await make(IncidentStatus.CONFIRMED)

    for text in (None, "", " \n "):
        failure = await refused(
            db_session,
            incident,
            Action.CLOSE,
            IncidentStatus.CONFIRMED,
            text,
            role=Role.HEAD_OF_SECURITY,
        )
        assert (failure.status, failure.code) == (400, "MEASURES_REQUIRED")

    closed = await act(
        db_session,
        incident,
        Action.CLOSE,
        IncidentStatus.CONFIRMED,
        "  Guards sent.  ",
        role=Role.HEAD_OF_SECURITY,
    )
    assert closed.status is IncidentStatus.CLOSED
    assert closed.closed_at == NOW
    assert closed.measures == "Guards sent."


# Refusals


async def test_stale_expected_status_is_refused(
    db_session: AsyncSession, make: Any
) -> None:
    # Someone else took it a moment ago; this screen still shows NEW.
    incident = await make(IncidentStatus.IN_PROGRESS)

    failure = await refused(
        db_session, incident, Action.TAKE_INTO_WORK, IncidentStatus.NEW
    )

    assert (failure.status, failure.code) == (409, "STATUS_CHANGED")
    assert failure.current is IncidentStatus.IN_PROGRESS


@pytest.mark.acceptance("T-INC-04")
async def test_move_the_state_machine_forbids_is_refused(
    db_session: AsyncSession, make: Any
) -> None:
    # A NEW incident cannot be confirmed: it must be taken first.
    incident = await make(IncidentStatus.NEW)

    failure = await refused(db_session, incident, Action.CONFIRM, IncidentStatus.NEW)

    assert (failure.status, failure.code) == (409, "INVALID_TRANSITION")
    assert failure.current is IncidentStatus.NEW


@pytest.mark.acceptance("T-AC-04")
async def test_wrong_role_is_refused_even_here(
    db_session: AsyncSession, make: Any
) -> None:
    # The endpoint checks the permission first; this is the second line.
    incident = await make(IncidentStatus.NEW)

    for role in (Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR):
        failure = await refused(
            db_session, incident, Action.TAKE_INTO_WORK, IncidentStatus.NEW, role=role
        )
        assert (failure.status, failure.code) == (403, "FORBIDDEN")


async def test_role_is_checked_before_the_status(
    db_session: AsyncSession, make: Any
) -> None:
    # A role that may never take learns nothing, not even the status: a
    # 403 without current, never a 409 that names it (SRS §10).
    incident = await make(IncidentStatus.IN_PROGRESS)

    failure = await refused(
        db_session,
        incident,
        Action.TAKE_INTO_WORK,
        IncidentStatus.NEW,  # stale too
        role=Role.HEAD_OF_SECURITY,
    )

    assert (failure.status, failure.code) == (403, "FORBIDDEN")
    assert failure.current is None


async def test_unknown_incident_is_not_found(db_session: AsyncSession) -> None:
    failure = await refused(
        db_session, uuid.uuid4(), Action.TAKE_INTO_WORK, IncidentStatus.NEW
    )
    assert (failure.status, failure.code) == (404, "NOT_FOUND")
    assert failure.current is None


async def test_refusal_changes_nothing(db_session: AsyncSession, make: Any) -> None:
    incident = await make(IncidentStatus.NEW)
    escalation = Timer(
        incident_id=incident.id, kind=TimerKind.ESCALATION, deadline_at=NOW
    )
    db_session.add(escalation)
    await db_session.flush()

    await refused(db_session, incident, Action.CONFIRM, IncidentStatus.NEW)

    assert (await fresh(db_session, incident)).status is IncidentStatus.NEW
    await db_session.refresh(escalation)
    assert escalation.state is TimerState.PENDING
    assert await audit(db_session) == []


async def test_measures_are_checked_after_the_move(
    db_session: AsyncSession, make: Any
) -> None:
    # Closing a NEW incident without measures: the move is the real problem.
    incident = await make(IncidentStatus.NEW)

    failure = await refused(
        db_session,
        incident,
        Action.CLOSE,
        IncidentStatus.NEW,
        role=Role.HEAD_OF_SECURITY,
    )
    assert failure.code == "INVALID_TRANSITION"


# Locking


async def test_incident_is_locked_before_it_is_checked(
    db_session: AsyncSession, make: Any
) -> None:
    # Without the lock, two takes at the same moment could both read NEW.
    incident = await make(IncidentStatus.NEW)
    statements: list[str] = []

    def capture(*args: Any) -> None:
        statements.append(args[2])  # (connection, cursor, statement, ...)

    engine = (await db_session.connection()).sync_engine
    sa_event.listen(engine, "before_cursor_execute", capture)
    try:
        await act(db_session, incident, Action.TAKE_INTO_WORK, IncidentStatus.NEW)
    finally:
        sa_event.remove(engine, "before_cursor_execute", capture)

    (lookup,) = [
        sql
        for sql in statements
        if sql.startswith("SELECT") and "WHERE incidents.id" in sql
    ]
    assert lookup.rstrip().endswith("FOR UPDATE")


async def test_status_is_read_from_the_database(
    db_session: AsyncSession, make: Any
) -> None:
    # The session still holds the incident as NEW; another request took it.
    incident = await make(IncidentStatus.NEW)
    await db_session.execute(
        update(Incident)
        .where(Incident.id == incident.id)
        .values(status=IncidentStatus.IN_PROGRESS, version=Incident.version + 1)
        .execution_options(synchronize_session=False)
    )

    failure = await refused(
        db_session, incident, Action.TAKE_INTO_WORK, IncidentStatus.NEW
    )
    assert failure.code == "STATUS_CHANGED"


# The failed-attempt entry


def test_failed_entry_records_what_was_tried_and_why() -> None:
    incident_id = uuid.uuid4()
    request = ActionRequest(
        action=Action.TAKE_INTO_WORK, expected_status=IncidentStatus.NEW
    )
    failure = ActionFailed(
        409, "STATUS_CHANGED", "changed", current=IncidentStatus.IN_PROGRESS
    )

    entry = failed_entry(
        incident_id=incident_id,
        request=request,
        failure=failure,
        actor_id=OPERATOR,
        actor_role=Role.OPERATOR,
        request_id="req-2",
    )

    assert entry.result is AuditResult.FAILED  # a rule of the incident
    assert entry.reason == "STATUS_CHANGED"
    assert entry.object_id == str(incident_id)
    assert entry.access_context == {
        "request_id": "req-2",
        "trigger": "OPERATOR",
        "from_status": "IN_PROGRESS",
        "to_status": "IN_PROGRESS",
        "expected_status": "NEW",
    }


@pytest.mark.parametrize(
    ("status", "code", "result"),
    [
        (403, "FORBIDDEN", AuditResult.DENIED),
        (404, "NOT_FOUND", AuditResult.DENIED),
        (409, "INVALID_TRANSITION", AuditResult.FAILED),
        (400, "MEASURES_REQUIRED", AuditResult.FAILED),
    ],
)
def test_denied_access_and_failed_rules_are_told_apart(
    status: int, code: str, result: AuditResult
) -> None:
    # SRS §5.5: a role refused or an unknown incident is a denied-access
    # entry (BE-FR-72); the rest are failed attempts.
    entry = failed_entry(
        incident_id=uuid.uuid4(),
        request=ActionRequest(action=Action.CLOSE, expected_status=IncidentStatus.NEW),
        failure=ActionFailed(status, code, "refused"),
        actor_id=OPERATOR,
        actor_role=Role.OPERATOR,
        request_id=None,
    )
    assert entry.result is result


def test_failed_entry_of_an_unknown_incident_has_no_status() -> None:
    entry = failed_entry(
        incident_id=uuid.uuid4(),
        request=ActionRequest(
            action=Action.CONFIRM, expected_status=IncidentStatus.IN_PROGRESS
        ),
        failure=ActionFailed(404, "NOT_FOUND", "not found"),
        actor_id=OPERATOR,
        actor_role=Role.OPERATOR,
        request_id=None,
    )
    assert "from_status" not in entry.access_context
    assert "request_id" not in entry.access_context
