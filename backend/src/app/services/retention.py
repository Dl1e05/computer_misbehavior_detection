"""Retention: deleting rows past their retention period (OQ-17).

Demo periods only, set in Settings, until the legal review sets real ones
(ТЗ §13.3). Audit entries and incidents are never deleted (OQ-24); the
app's database role could not delete audit entries anyway.

A participant's face vector is biometric data (SRS §14.6): each one deleted
gets its own audit entry, so the trail shows when it went. Its
identification result stays.

Each run deletes at most BATCH rows of each table, so a backlog (the worker
was stopped for weeks) never holds a long transaction: `more` asks for the
next run at once.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Self

from sqlalchemy import ColumnElement, delete, exists, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from app.config import Settings
from app.db.models import (
    AuditEntry,
    AuthSession,
    ClockSkewRecord,
    DeadLetter,
    Identification,
    Notification,
    Participant,
    ParticipantEmbedding,
    ProcessedEvent,
)
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.state_machine import Actor as Trigger

BATCH = 1000
EMBEDDING_DELETED = "participant_embedding.deleted"


@dataclass(frozen=True)
class RetentionRules:
    """How long each table keeps its rows."""

    processed_events: timedelta
    dead_letters: timedelta
    clock_skew_records: timedelta
    notifications: timedelta
    # Counted from the session's end, not its start.
    auth_sessions: timedelta
    participant_embeddings: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            processed_events=timedelta(days=settings.retention_processed_events_days),
            dead_letters=timedelta(days=settings.retention_dead_letters_days),
            clock_skew_records=timedelta(days=settings.retention_clock_skew_days),
            notifications=timedelta(days=settings.retention_notifications_days),
            auth_sessions=timedelta(days=settings.retention_sessions_days),
            participant_embeddings=timedelta(
                days=settings.retention_participant_embeddings_days
            ),
        )


@dataclass(frozen=True)
class RetentionResult:
    # Rows deleted per table, by table name; every swept table is listed.
    deleted: dict[str, int]
    # Some table filled its batch: more rows may be due.
    more: bool

    @property
    def total(self) -> int:
        return sum(self.deleted.values())


@dataclass(frozen=True)
class _Sweep:
    model: type[Any]
    key: InstrumentedAttribute[Any]
    expired: ColumnElement[bool]
    # The app changes its rows after writing them (a notification marked
    # delivered, a logout). A row another transaction holds is skipped, not
    # waited for: the timer worker must not stall; a later run takes it.
    # Write-once tables need no lock, and the app may not lock some of
    # them (FOR UPDATE needs UPDATE, revoked on clock_skew_records).
    changed: bool = False


async def delete_expired_rows(
    session: AsyncSession, rules: RetentionRules, *, now: datetime
) -> RetentionResult:
    """Deletes one batch of each table's rows older than its period.

    "Older than": a row exactly at the limit is kept. The caller commits.
    """
    sweeps = [
        _Sweep(
            ProcessedEvent,
            ProcessedEvent.event_id,
            ProcessedEvent.processed_at < now - rules.processed_events,
        ),
        _Sweep(
            DeadLetter,
            DeadLetter.id,
            DeadLetter.received_at < now - rules.dead_letters,
        ),
        _Sweep(
            ClockSkewRecord,
            ClockSkewRecord.id,
            ClockSkewRecord.received_at < now - rules.clock_skew_records,
        ),
        _Sweep(
            Notification,
            Notification.id,
            Notification.created_at < now - rules.notifications,
            changed=True,
        ),
        _Sweep(
            AuthSession,
            AuthSession.id,
            # Ended by expiry or by logout, whichever came first.
            or_(
                AuthSession.expires_at < now - rules.auth_sessions,
                AuthSession.revoked_at < now - rules.auth_sessions,
            ),
            changed=True,
        ),
    ]
    deleted: dict[str, int] = {}
    for sweep in sweeps:
        model, key = sweep.model, sweep.key
        due = select(key).where(sweep.expired).limit(BATCH)
        if sweep.changed:
            due = due.with_for_update(skip_locked=True)
        # Two statements, not DELETE ... WHERE key IN (due): Postgres may run
        # that subquery again for every row it checks, and SKIP LOCKED then
        # skips the rows the DELETE has just removed and returns the next
        # ones, so the LIMIT no longer holds. Chosen by the table's
        # statistics, so it happened only now and then.
        keys = list((await session.scalars(due)).all())
        if keys:
            rows = await session.execute(
                delete(model).where(key.in_(keys)).returning(key)
            )
            deleted[model.__tablename__] = len(rows.all())
        else:
            deleted[model.__tablename__] = 0
    deleted[ParticipantEmbedding.__tablename__] = await _delete_embeddings(
        session, rules.participant_embeddings, now=now
    )
    return RetentionResult(
        deleted=deleted, more=any(count >= BATCH for count in deleted.values())
    )


async def _delete_embeddings(
    session: AsyncSession, period: timedelta, *, now: datetime
) -> int:
    """Deletes one batch of participants' face vectors older than the
    period, each with an audit entry; returns how many.

    A vector whose search may still run (due, or waiting for a retry) is
    kept: deleted, the search would end as no_usable_face. Only a search
    can make itself due again, so once its next_attempt_at is empty the
    vector is never needed. The search holds its identification while it
    runs, but its committed next_attempt_at is still set then, so the
    vector is kept. No lock on the vectors: they are never changed, and
    the app may not lock them (UPDATE is revoked).
    """
    searching = exists().where(
        Identification.participant_id == ParticipantEmbedding.participant_id,
        Identification.next_attempt_at.is_not(None),
    )
    due = (
        select(ParticipantEmbedding.id)
        .where(ParticipantEmbedding.created_at < now - period, ~searching)
        .limit(BATCH)
    )
    rows = (
        await session.execute(
            delete(ParticipantEmbedding)
            .where(ParticipantEmbedding.id.in_(due.scalar_subquery()))
            .returning(
                ParticipantEmbedding.participant_id,
                ParticipantEmbedding.created_at,
            )
        )
    ).all()
    if not rows:
        return 0
    owners = await session.execute(
        select(Participant.id, Participant.incident_id).where(
            Participant.id.in_([row.participant_id for row in rows])
        )
    )
    incidents = {participant_id: incident_id for participant_id, incident_id in owners}
    for participant_id, created_at in rows:
        session.add(
            AuditEntry(
                actor_id=None,
                actor_role=None,
                action=EMBEDDING_DELETED,
                object_type=AuditObjectType.PARTICIPANT,
                object_id=str(participant_id),
                result=AuditResult.SUCCESS,
                reason="retention",
                access_context=audit_context(
                    None,
                    trigger=Trigger.TIMER.value,
                    incident_id=str(incidents[participant_id]),
                    created_at=created_at.isoformat(),
                    retention_days=period.days,
                ),
            )
        )
    await session.flush()
    return len(rows)
