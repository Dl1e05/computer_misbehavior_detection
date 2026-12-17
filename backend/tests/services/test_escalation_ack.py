"""The Head of Security acknowledging an escalation (SRS §12.2, proposed)."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import event as sa_event
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import ROLE_PERMISSIONS, Permission
from app.db.models import AuditEntry, Escalation, Incident, Notification, User
from app.domain.audit import AuditResult
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind
from app.services.incident_actions import (
    ACKNOWLEDGE,
    ActionFailed,
    acknowledge_escalations,
    acknowledge_failed_entry,
)

NOW = datetime(2026, 12, 12, 9, 0, tzinfo=UTC)


@pytest.fixture
async def heads(db_session: AsyncSession) -> list[User]:
    made = [
        User(login=f"hos-{n}", password_hash="x", role=Role.HEAD_OF_SECURITY)
        for n in range(2)
    ]
    db_session.add_all(made)
    await db_session.flush()
    return made


@pytest.fixture
def make(db_session: AsyncSession, camera_id: uuid.UUID) -> Any:
    async def create(
        status: IncidentStatus = IncidentStatus.NEW, *, escalated: bool = True
    ) -> Incident:
        incident = Incident(
            incident_type=IncidentType.FALL,
            severity=Severity.HIGH,
            status=status,
            camera_id=camera_id,
            occurred_at=NOW,
            created_received_at=NOW,
            model_version="test-model-1",
            # A closed incident must have measures (I7).
            measures="Area checked." if status is IncidentStatus.CLOSED else None,
        )
        db_session.add(incident)
        await db_session.flush()
        if escalated:
            db_session.add(
                Escalation(
                    incident_id=incident.id,
                    level=1,
                    raised_at=NOW - timedelta(seconds=5),
                )
            )
            await db_session.flush()
        return incident

    return create


async def ack(
    session: AsyncSession,
    incident_id: uuid.UUID,
    head: User,
    *,
    at: datetime = NOW,
    role: Role = Role.HEAD_OF_SECURITY,
) -> list[Escalation]:
    return await acknowledge_escalations(
        session,
        incident_id,
        actor_id=head.id,
        actor_role=role,
        now=at,
        request_id="req-7",
    )


async def entries(session: AsyncSession) -> list[AuditEntry]:
    return list(
        await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == ACKNOWLEDGE)
            .order_by(AuditEntry.id)
        )
    )


async def notifications(session: AsyncSession) -> list[Notification]:
    return list(
        await session.scalars(
            select(Notification).where(
                Notification.payload_ref == "escalation.acknowledged"
            )
        )
    )


async def test_first_acknowledgement_is_recorded(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    incident = await make()

    (escalation,) = await ack(db_session, incident.id, heads[0])

    assert (escalation.level, escalation.acknowledged_by) == (1, heads[0].id)
    assert escalation.acknowledged_at == NOW
    assert escalation.version == 2
    (entry,) = await entries(db_session)
    assert (entry.actor_id, entry.object_id, entry.result) == (
        heads[0].id,
        str(incident.id),
        AuditResult.SUCCESS,
    )
    assert entry.access_context == {"request_id": "req-7", "levels": [1]}
    # To the Head of Security only (§9.4), as an escalation message.
    (row,) = await notifications(db_session)
    assert (row.target_role, row.kind, row.incident_id) == (
        Role.HEAD_OF_SECURITY,
        NotificationKind.ESCALATION,
        incident.id,
    )
    # Seen, not handled: the incident stays NEW (§5.3).
    await db_session.refresh(incident)
    assert incident.status is IncidentStatus.NEW


async def test_acknowledging_again_changes_nothing(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    # The second screen is told who saw it first. Its call is audited too
    # (BE-FR-73), with no levels; no second message.
    incident = await make()
    await ack(db_session, incident.id, heads[0])

    (escalation,) = await ack(
        db_session, incident.id, heads[1], at=NOW + timedelta(seconds=3)
    )

    assert (escalation.acknowledged_by, escalation.acknowledged_at) == (
        heads[0].id,
        NOW,
    )
    assert escalation.version == 2
    first, second = await entries(db_session)
    assert (first.actor_id, first.access_context["levels"]) == (heads[0].id, [1])
    assert (second.actor_id, second.access_context["levels"]) == (heads[1].id, [])
    assert len(await notifications(db_session)) == 1


async def test_rows_already_loaded_are_read_again(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    # The session holds the escalation as unseen (e.g. read by the card
    # earlier in the request); the answer must show the acknowledgement.
    incident = await make()
    loaded = await db_session.scalar(select(Escalation))
    assert loaded is not None
    await db_session.refresh(loaded)
    assert loaded.acknowledged_at is None

    (escalation,) = await ack(db_session, incident.id, heads[0])

    assert escalation is loaded
    assert (escalation.acknowledged_at, escalation.version) == (NOW, 2)


@pytest.mark.parametrize(
    "status",
    [IncidentStatus.IN_PROGRESS, IncidentStatus.CLOSED],
)
async def test_any_status_may_be_acknowledged(
    db_session: AsyncSession, make: Any, heads: list[User], status: IncidentStatus
) -> None:
    incident = await make(status)

    (escalation,) = await ack(db_session, incident.id, heads[0])

    assert escalation.acknowledged_by == heads[0].id
    await db_session.refresh(incident)
    assert incident.status is status


async def test_only_unseen_levels_are_acknowledged(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    # One escalation today (OQ-09); a later level must not take over the
    # first one's acknowledgement.
    incident = await make()
    await ack(db_session, incident.id, heads[0])
    db_session.add(Escalation(incident_id=incident.id, level=2, raised_at=NOW))
    await db_session.flush()

    first, second = await ack(
        db_session, incident.id, heads[1], at=NOW + timedelta(seconds=9)
    )

    assert (first.acknowledged_by, first.acknowledged_at) == (heads[0].id, NOW)
    assert (second.acknowledged_by, second.acknowledged_at) == (
        heads[1].id,
        NOW + timedelta(seconds=9),
    )
    assert [e.access_context["levels"] for e in await entries(db_session)] == [
        [1],
        [2],
    ]


async def test_no_escalation_is_refused(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    incident = await make(escalated=False)

    with pytest.raises(ActionFailed) as failed:
        await ack(db_session, incident.id, heads[0])

    assert (failed.value.status, failed.value.code) == (409, "NO_ESCALATION")
    assert failed.value.current is IncidentStatus.NEW
    assert await entries(db_session) == []
    assert await notifications(db_session) == []


async def test_unknown_incident_is_not_found(
    db_session: AsyncSession, heads: list[User]
) -> None:
    with pytest.raises(ActionFailed) as failed:
        await ack(db_session, uuid.uuid4(), heads[0])

    assert (failed.value.status, failed.value.code) == (404, "NOT_FOUND")


async def test_seeing_escalations_is_not_enough(
    db_session: AsyncSession,
    make: Any,
    heads: list[User],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incident = await make()
    monkeypatch.setitem(
        ROLE_PERMISSIONS,
        Role.HEAD_OF_SECURITY,
        frozenset({Permission.ESCALATIONS_VIEW}),
    )

    with pytest.raises(ActionFailed) as failed:
        await ack(db_session, incident.id, heads[0])

    assert failed.value.status == 403


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.ADMINISTRATOR])
async def test_other_roles_are_refused_even_here(
    db_session: AsyncSession, make: Any, heads: list[User], role: Role
) -> None:
    incident = await make()

    with pytest.raises(ActionFailed) as failed:
        await ack(db_session, incident.id, heads[0], role=role)

    assert (failed.value.status, failed.value.code) == (403, "FORBIDDEN")
    escalation = await db_session.scalar(select(Escalation))
    assert escalation is not None
    await db_session.refresh(escalation)
    assert escalation.acknowledged_at is None


async def test_a_rolled_back_acknowledgement_leaves_nothing(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    incident = await make()

    savepoint = await db_session.begin_nested()
    await ack(db_session, incident.id, heads[0])
    await savepoint.rollback()

    escalation = await db_session.scalar(select(Escalation))
    assert escalation is not None
    await db_session.refresh(escalation)
    assert (escalation.acknowledged_by, escalation.acknowledged_at) == (None, None)
    assert await entries(db_session) == []
    assert await notifications(db_session) == []


async def test_incident_is_locked_first(
    db_session: AsyncSession, make: Any, heads: list[User]
) -> None:
    # Two acknowledgements at once run one after the other, and the timer
    # worker cannot raise an escalation between the update and the read.
    incident = await make()
    statements: list[str] = []

    def capture(*args: Any) -> None:
        statements.append(args[2])  # (connection, cursor, statement, ...)

    engine = (await db_session.connection()).sync_engine
    sa_event.listen(engine, "before_cursor_execute", capture)
    try:
        await ack(db_session, incident.id, heads[0])
    finally:
        sa_event.remove(engine, "before_cursor_execute", capture)

    assert "FROM incidents" in statements[0]
    assert statements[0].rstrip().endswith("FOR UPDATE")


@pytest.mark.parametrize(
    ("status", "code", "result"),
    [
        (403, "FORBIDDEN", AuditResult.DENIED),
        (404, "NOT_FOUND", AuditResult.DENIED),
        (409, "NO_ESCALATION", AuditResult.FAILED),
    ],
)
def test_failed_entry_tells_denied_from_failed(
    status: int, code: str, result: AuditResult
) -> None:
    incident_id, actor_id = uuid.uuid4(), uuid.uuid4()

    entry = acknowledge_failed_entry(
        incident_id=incident_id,
        failure=ActionFailed(status, code, "x"),
        actor_id=actor_id,
        actor_role=Role.OPERATOR,
        request_id="req-9",
    )

    assert (entry.action, entry.object_id, entry.result, entry.reason) == (
        ACKNOWLEDGE,
        str(incident_id),
        result,
        code,
    )
    assert (entry.actor_id, entry.actor_role) == (actor_id, Role.OPERATOR)
    assert entry.access_context == {"request_id": "req-9"}
