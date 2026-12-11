"""Firing due timers: T4 and the 30 s escalation (SRS §6.5, BE-FR-24..28)."""

import logging
import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.exc import StatementError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.errors import describe, is_database_unavailable
from app.db.models import AuditEntry, Escalation, Incident, Timer
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import IncidentStatus, TimerKind, TimerState
from app.domain.state_machine import Actor, TransitionResult, check_transition
from app.services.realtime import MessageType, announce

logger = logging.getLogger(__name__)

BATCH = 100


_EXPECTED = {
    TimerKind.SUSPICION_TIMEOUT: IncidentStatus.SUSPECTED,
    TimerKind.ESCALATION: IncidentStatus.NEW,
}


async def fire_due_timers(
    session_factory: async_sessionmaker[AsyncSession],
    now: datetime,
    *,
    broken: set[uuid.UUID] | None = None,
) -> int:
    """Fires the due timers, one transaction each; returns how many fired.

    A timer that fails for a reason other than a database outage is added to
    `broken` and left out of later calls given the same set. It stays PENDING
    in the database, so a restart (perhaps with the bug fixed) tries it
    again; meanwhile it cannot fill every batch and block the others.
    """
    statement = (
        select(Timer.id, Timer.incident_id)
        .where(Timer.state == TimerState.PENDING, Timer.deadline_at <= now)
        .order_by(Timer.deadline_at)
        .limit(BATCH)
    )
    if broken:
        statement = statement.where(Timer.id.not_in(broken))
    async with session_factory() as session:
        due = (await session.execute(statement)).all()

    fired = 0
    for timer_id, incident_id in due:
        try:
            if await _fire_one(session_factory, timer_id, incident_id, now):
                fired += 1
        except Exception as error:
            if is_database_unavailable(error):
                raise
            if broken is not None:
                broken.add(timer_id)
            logger.error(
                "timer %s failed, left until restart (%s)",
                timer_id,
                describe(error),
                # Our own errors get a traceback; SQL errors would print the
                # statement's parameters.
                exc_info=not isinstance(error, StatementError),
            )
    return fired


async def _fire_one(
    session_factory: async_sessionmaker[AsyncSession],
    timer_id: uuid.UUID,
    incident_id: uuid.UUID,
    now: datetime,
) -> bool:
    async with session_factory() as session:
        incident = await session.scalar(
            select(Incident)
            .where(Incident.id == incident_id)
            .with_for_update(skip_locked=True)
        )
        if incident is None:
            return False
        timer = await session.scalar(
            select(Timer)
            .where(Timer.id == timer_id, Timer.state == TimerState.PENDING)
            .with_for_update()
        )
        if timer is None:
            return False
        if incident.status is not _EXPECTED[timer.kind]:
            timer.state = TimerState.CANCELLED
            await session.commit()
            return False
        if timer.kind is TimerKind.SUSPICION_TIMEOUT:
            allowed = check_transition(
                IncidentStatus.SUSPECTED,
                IncidentStatus.NOT_CONFIRMED,
                Actor.TIMER,
                incident.incident_type,
            )
            if allowed is not TransitionResult.ALLOWED:
                raise ValueError(f"{incident.incident_type} cannot time out")
            incident.status = IncidentStatus.NOT_CONFIRMED
            await announce(session, MessageType.SUSPICION_RESOLVED, incident)
            session.add(
                _timer_entry(
                    incident,
                    timer,
                    action="incident.transition",
                    context={
                        "from_status": IncidentStatus.SUSPECTED.value,
                        "to_status": IncidentStatus.NOT_CONFIRMED.value,
                    },
                )
            )
        else:
            # Escalation: no status change, the incident stays NEW (SRS §5.3)
            session.add(Escalation(incident_id=incident.id, level=1, raised_at=now))
            await announce(session, MessageType.ESCALATION_RAISED, incident)
            session.add(
                _timer_entry(
                    incident,
                    timer,
                    action="incident.escalated",
                    context={
                        "level": 1,
                        "severity": incident.severity.value,
                    },
                )
            )
        timer.state = TimerState.FIRED
        timer.fired_at = now
        await session.commit()
        return True


def _timer_entry(
    incident: Incident,
    timer: Timer,
    *,
    action: str,
    context: dict[str, object],
) -> AuditEntry:
    return AuditEntry(
        actor_id=None,
        actor_role=None,
        action=action,
        object_type=AuditObjectType.INCIDENT,
        object_id=str(incident.id),
        result=AuditResult.SUCCESS,
        access_context={
            "timer_id": str(timer.id),
            "trigger": Actor.TIMER.value,
            **context,
        },
    )
