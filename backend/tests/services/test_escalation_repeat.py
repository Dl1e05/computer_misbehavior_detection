"""Repeat escalations (BE-FR-35, OQ-09): off by default; when on, the next
level comes while the incident is NEW and nobody acknowledged it."""

import uuid
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.db.models import (
    AuditEntry,
    Escalation,
    Incident,
    Notification,
    Timer,
    User,
)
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
    ActionRequest,
    acknowledge_escalations,
    perform,
)
from app.services.timers import NO_REPEAT, EscalationRepeat, fire_due_timers

T0 = datetime(2026, 12, 28, 9, 0, tzinfo=UTC)
DUE = T0 + timedelta(seconds=30)
EVERY = timedelta(seconds=60)
ON = EscalationRepeat(every=EVERY, max_level=3)


@pytest.fixture
async def sessions(db_session: AsyncSession) -> async_sessionmaker[AsyncSession]:
    # The service commits; joining the test's transaction rolls it back after.
    return async_sessionmaker(
        bind=await db_session.connection(),
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
    )


async def stored[M](session: AsyncSession, model: type[M]) -> Sequence[M]:
    """Rows as the database has them, not as the session remembers them."""
    statement = select(model).execution_options(populate_existing=True)
    return (await session.scalars(statement)).all()


@pytest.fixture
async def incident(db_session: AsyncSession, camera_id: uuid.UUID) -> Incident:
    """A NEW incident with its escalation timer due at DUE."""
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=IncidentStatus.NEW,
        camera_id=camera_id,
        occurred_at=T0,
        created_received_at=T0,
        model_version="test-model-1",
    )
    db_session.add(incident)
    await db_session.flush()
    db_session.add(
        Timer(incident_id=incident.id, kind=TimerKind.ESCALATION, deadline_at=DUE)
    )
    await db_session.flush()
    return incident


@pytest.fixture
async def head(db_session: AsyncSession) -> User:
    user = User(login="hos-1", password_hash="x", role=Role.HEAD_OF_SECURITY)
    db_session.add(user)
    await db_session.flush()
    return user


async def levels(session: AsyncSession) -> list[int]:
    return sorted(e.level for e in await stored(session, Escalation))


async def pending(session: AsyncSession) -> list[datetime]:
    return [
        t.deadline_at
        for t in await stored(session, Timer)
        if t.state is TimerState.PENDING
    ]


# Off (the default)


async def test_off_by_default_one_escalation(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    assert await fire_due_timers(sessions, DUE) == 1
    assert await fire_due_timers(sessions, DUE + 10 * EVERY) == 0

    assert await levels(db_session) == [1]
    assert await pending(db_session) == []


def test_settings_turn_it_on(migrated_db: Settings) -> None:
    assert EscalationRepeat.from_settings(migrated_db) == EscalationRepeat(
        every=None, max_level=3
    )
    on = migrated_db.model_copy(
        update={"escalation_repeat_seconds": 45, "escalation_max_level": 5}
    )
    assert EscalationRepeat.from_settings(on) == EscalationRepeat(
        every=timedelta(seconds=45), max_level=5
    )


async def test_a_single_level_means_no_repeat(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    once = EscalationRepeat(every=EVERY, max_level=1)

    await fire_due_timers(sessions, DUE, repeat=once)

    assert await levels(db_session) == [1]
    assert await pending(db_session) == []


# On


async def test_levels_follow_until_the_last_one(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    assert await fire_due_timers(sessions, DUE, repeat=ON) == 1
    assert await levels(db_session) == [1]
    assert await pending(db_session) == [DUE + EVERY]

    # Not before its time.
    assert await fire_due_timers(sessions, DUE + EVERY / 2, repeat=ON) == 0

    assert await fire_due_timers(sessions, DUE + EVERY, repeat=ON) == 1
    assert await levels(db_session) == [1, 2]
    assert await pending(db_session) == [DUE + 2 * EVERY]

    assert await fire_due_timers(sessions, DUE + 2 * EVERY, repeat=ON) == 1
    # The last level is not repeated.
    assert await levels(db_session) == [1, 2, 3]
    assert await pending(db_session) == []
    assert await fire_due_timers(sessions, DUE + 10 * EVERY, repeat=ON) == 0
    assert await levels(db_session) == [1, 2, 3]


async def test_each_level_is_audited_with_its_number(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)
    await fire_due_timers(sessions, DUE + EVERY, repeat=ON)

    entries = [
        e
        for e in await stored(db_session, AuditEntry)
        if e.action == "incident.escalated"
    ]
    assert sorted(e.access_context["level"] for e in entries) == [1, 2]
    (second,) = [e for e in await stored(db_session, Escalation) if e.level == 2]
    assert second.raised_at == DUE + EVERY


async def test_a_late_worker_raises_one_level_not_a_burst(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)
    back = DUE + 5 * EVERY  # the worker was down meanwhile

    assert await fire_due_timers(sessions, back, repeat=ON) == 1

    assert await levels(db_session) == [1, 2]
    # Counted from when it fired, not from the missed deadline.
    assert await pending(db_session) == [back + EVERY]


# What stops it


async def test_taking_it_into_work_stops_the_repeats(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)

    await perform(
        db_session,
        incident.id,
        ActionRequest(Action.TAKE_INTO_WORK, IncidentStatus.NEW),
        actor_id=uuid.uuid4(),
        actor_role=Role.OPERATOR,
        now=DUE + EVERY / 2,
        request_id="req-1",
    )
    await db_session.flush()

    assert await pending(db_session) == []
    assert await fire_due_timers(sessions, DUE + EVERY, repeat=ON) == 0
    assert await levels(db_session) == [1]


async def test_acknowledging_stops_the_repeats(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
    head: User,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)

    await acknowledge_escalations(
        db_session,
        incident.id,
        actor_id=head.id,
        actor_role=Role.HEAD_OF_SECURITY,
        now=DUE + EVERY / 2,
        request_id="req-1",
    )
    await db_session.flush()

    assert await pending(db_session) == []
    assert await fire_due_timers(sessions, DUE + EVERY, repeat=ON) == 0
    assert await levels(db_session) == [1]
    # Still NEW: seen is not taken.
    (stored_incident,) = await stored(db_session, Incident)
    assert stored_incident.status is IncidentStatus.NEW


async def test_acknowledging_with_repeats_off_changes_no_timer(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
    head: User,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=NO_REPEAT)
    before = [(t.id, t.state) for t in await stored(db_session, Timer)]

    await acknowledge_escalations(
        db_session,
        incident.id,
        actor_id=head.id,
        actor_role=Role.HEAD_OF_SECURITY,
        now=DUE + EVERY,
        request_id="req-1",
    )
    await db_session.flush()

    assert [(t.id, t.state) for t in await stored(db_session, Timer)] == before


async def test_a_suspicion_timer_is_never_repeated(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    camera_id: uuid.UUID,
) -> None:
    # Repeats are for escalations only: T4 ends the suspicion once.
    fight = Incident(
        incident_type=IncidentType.FIGHT,
        severity=Severity.CRITICAL,
        status=IncidentStatus.SUSPECTED,
        camera_id=camera_id,
        occurred_at=T0,
        created_received_at=T0,
        model_version="test-model-1",
    )
    db_session.add(fight)
    await db_session.flush()
    db_session.add(
        Timer(incident_id=fight.id, kind=TimerKind.SUSPICION_TIMEOUT, deadline_at=DUE)
    )
    await db_session.flush()

    assert await fire_due_timers(sessions, DUE, repeat=ON) == 1

    (stored_fight,) = await stored(db_session, Incident)
    assert stored_fight.status is IncidentStatus.NOT_CONFIRMED
    assert await pending(db_session) == []
    assert await levels(db_session) == []


# Settings changed while a repeat waits (review #47)


async def raised_messages(session: AsyncSession) -> int:
    return sum(
        n.payload_ref == "escalation.raised"
        for n in await stored(session, Notification)
    )


async def escalated_entries(session: AsyncSession) -> int:
    return sum(
        e.action == "incident.escalated" for e in await stored(session, AuditEntry)
    )


async def test_a_waiting_repeat_is_dropped_once_repeats_are_off(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)
    assert await pending(db_session) == [DUE + EVERY]
    messages, entries = (
        await raised_messages(db_session),
        await escalated_entries(db_session),
    )

    # The worker came back with repeats off: what it builds from settings
    # with ESCALATION_REPEAT_SECONDS=0, the maximum left as it was.
    off = EscalationRepeat(every=None, max_level=ON.max_level)
    assert await fire_due_timers(sessions, DUE + EVERY, repeat=off) == 0

    assert await levels(db_session) == [1]
    assert await pending(db_session) == []
    states = sorted(t.state for t in await stored(db_session, Timer))
    assert states == [TimerState.CANCELLED, TimerState.FIRED]
    # Nothing rang and nothing was audited for it.
    assert await raised_messages(db_session) == messages
    assert await escalated_entries(db_session) == entries


async def test_a_waiting_repeat_above_a_lowered_maximum_is_dropped(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    await fire_due_timers(sessions, DUE, repeat=ON)
    await fire_due_timers(sessions, DUE + EVERY, repeat=ON)
    assert await levels(db_session) == [1, 2]
    lowered = EscalationRepeat(every=EVERY, max_level=2)

    assert await fire_due_timers(sessions, DUE + 2 * EVERY, repeat=lowered) == 0

    assert await levels(db_session) == [1, 2]
    assert await pending(db_session) == []


async def test_a_waiting_repeat_within_the_new_maximum_still_comes(
    db_session: AsyncSession,
    sessions: async_sessionmaker[AsyncSession],
    incident: Incident,
) -> None:
    # Only what the settings no longer allow is dropped.
    await fire_due_timers(sessions, DUE, repeat=ON)
    raised = EscalationRepeat(every=EVERY, max_level=5)

    assert await fire_due_timers(sessions, DUE + EVERY, repeat=raised) == 1

    assert await levels(db_session) == [1, 2]
    assert await pending(db_session) == [DUE + 2 * EVERY]
