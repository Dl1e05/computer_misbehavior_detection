"""Retention: deleting rows past their retention period (OQ-17).

Demo periods only, set in Settings, until the legal review sets real ones
(ТЗ §13.3). Audit entries and incidents are never deleted (OQ-24); the
app's database role could not delete audit entries anyway.

Each run deletes at most BATCH rows of each table, so a backlog (the worker
was stopped for weeks) never holds a long transaction: `more` asks for the
next run at once.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Self

from sqlalchemy import ColumnElement, delete, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from app.config import Settings
from app.db.models import (
    AuthSession,
    ClockSkewRecord,
    DeadLetter,
    Notification,
    ProcessedEvent,
)

BATCH = 1000


@dataclass(frozen=True)
class RetentionRules:
    """How long each table keeps its rows."""

    processed_events: timedelta
    dead_letters: timedelta
    clock_skew_records: timedelta
    notifications: timedelta
    # Counted from the session's end, not its start.
    auth_sessions: timedelta

    @classmethod
    def from_settings(cls, settings: Settings) -> Self:
        return cls(
            processed_events=timedelta(days=settings.retention_processed_events_days),
            dead_letters=timedelta(days=settings.retention_dead_letters_days),
            clock_skew_records=timedelta(days=settings.retention_clock_skew_days),
            notifications=timedelta(days=settings.retention_notifications_days),
            auth_sessions=timedelta(days=settings.retention_sessions_days),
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
        rows = await session.execute(
            delete(model).where(key.in_(due.scalar_subquery())).returning(key)
        )
        deleted[model.__tablename__] = len(rows.all())
    return RetentionResult(
        deleted=deleted, more=any(count >= BATCH for count in deleted.values())
    )
