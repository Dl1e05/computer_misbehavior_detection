"""Reading the Audit Log (SRS §8.9, §10 rows 21-23, BE-FR-76).

Who sees which entries follows the role's permissions, row by row:
- AUDIT_VIEW_OWN (every role): the user's own entries, their denied
  attempts too, and the entries about their own account (e.g. failed
  logins on it, which have no actor); never identification entries, not
  even their own.
- AUDIT_VIEW_INCIDENTS (HOS): every entry about incidents and their data,
  whoever made it, the system included.
- AUDIT_VIEW_IDENTIFICATION (HOS): every identification entry.
A role with none of them sees nothing. The rule is one SQL condition, put
on every search, so no filter can reach past it.

Newest first, by id: ids grow in insert order, and a page ends at an id,
so entries written while someone pages are never shown twice. This is
insert order, not strictly time order: occurred_at is when the action's
transaction started, so two actions running at the same moment can show
slightly out of time order.
"""

import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import ColumnElement, and_, false, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import Permission, has_permission
from app.db.models import AuditEntry, User
from app.domain.audit import (
    IDENTIFICATION_OBJECT_TYPES,
    INCIDENT_OBJECT_TYPES,
    AuditObjectType,
    AuditResult,
)
from app.domain.incident import Role
from app.services.paging import InvalidCursor


@dataclass(frozen=True)
class Viewer:
    """Who is reading: the rule depends on both."""

    id: uuid.UUID
    role: Role


@dataclass(frozen=True)
class AuditFilters:
    """All optional; given ones must all match (SRS §8.9)."""

    actor_id: uuid.UUID | None = None
    action: str | None = None
    object_type: AuditObjectType | None = None
    # With object_type: "all entries for incident X" (BE-FR-76).
    object_id: str | None = None
    # occurred_at in [occurred_from, occurred_to), like the incident feed.
    occurred_from: datetime | None = None
    occurred_to: datetime | None = None
    result: AuditResult | None = None


@dataclass(frozen=True)
class AuditRow:
    entry: AuditEntry
    # The login now (actor_role is the role at the time). None for a
    # system entry, or a user no longer in the table.
    actor_login: str | None


@dataclass(frozen=True)
class AuditPage:
    rows: list[AuditRow]
    # None: there is no further page.
    next_cursor: str | None


def visible_to(viewer: Viewer) -> ColumnElement[bool]:
    """The entries this viewer may see, as one SQL condition."""
    allowed: list[ColumnElement[bool]] = []
    if has_permission(viewer.role, Permission.AUDIT_VIEW_OWN):
        allowed.append(
            and_(
                AuditEntry.actor_id == viewer.id,
                AuditEntry.object_type.not_in(IDENTIFICATION_OBJECT_TYPES),
            )
        )
        # About their own account, whoever (or nothing) made it: e.g. a
        # wrong password typed for their login, or a lockout. A failed
        # login for an unknown login names no account, so no one sees it.
        allowed.append(
            and_(
                AuditEntry.object_type == AuditObjectType.USER,
                AuditEntry.object_id == str(viewer.id),
            )
        )
    if has_permission(viewer.role, Permission.AUDIT_VIEW_INCIDENTS):
        allowed.append(AuditEntry.object_type.in_(INCIDENT_OBJECT_TYPES))
    if has_permission(viewer.role, Permission.AUDIT_VIEW_IDENTIFICATION):
        allowed.append(AuditEntry.object_type.in_(IDENTIFICATION_OBJECT_TYPES))
    return or_(*allowed) if allowed else false()


async def search(
    session: AsyncSession,
    viewer: Viewer,
    filters: AuditFilters,
    *,
    limit: int,
    cursor: str | None = None,
) -> AuditPage:
    """One page, newest first. Raises InvalidCursor for a cursor not ours."""
    statement = (
        select(AuditEntry, User.login)
        # No FK from the audit to users (it must never break on them): an
        # outer join, so an entry stays even without its user.
        .outerjoin(User, User.id == AuditEntry.actor_id)
        .where(visible_to(viewer), *_matching(filters))
    )
    if cursor is not None:
        statement = statement.where(AuditEntry.id < _decode(cursor))
    # One more than asked for: if it exists, there is a next page.
    found = (
        await session.execute(statement.order_by(AuditEntry.id.desc()).limit(limit + 1))
    ).all()
    rows = [AuditRow(entry=entry, actor_login=login) for entry, login in found]
    if len(rows) <= limit:
        return AuditPage(rows=rows, next_cursor=None)
    rows = rows[:limit]
    return AuditPage(rows=rows, next_cursor=_encode(rows[-1].entry.id))


def _matching(filters: AuditFilters) -> list[ColumnElement[bool]]:
    conditions: list[ColumnElement[bool]] = []
    if filters.actor_id is not None:
        conditions.append(AuditEntry.actor_id == filters.actor_id)
    if filters.action is not None:
        conditions.append(AuditEntry.action == filters.action)
    if filters.object_type is not None:
        conditions.append(AuditEntry.object_type == filters.object_type)
    if filters.object_id is not None:
        conditions.append(AuditEntry.object_id == filters.object_id)
    if filters.occurred_from is not None:
        conditions.append(AuditEntry.occurred_at >= filters.occurred_from)
    if filters.occurred_to is not None:
        conditions.append(AuditEntry.occurred_at < filters.occurred_to)
    if filters.result is not None:
        conditions.append(AuditEntry.result == filters.result)
    return conditions


def _encode(entry_id: int) -> str:
    return base64.urlsafe_b64encode(json.dumps({"id": entry_id}).encode()).decode()


def _decode(cursor: str) -> int:
    # Untrusted: anything that is not exactly what _encode makes is refused.
    try:
        loaded: Any = json.loads(base64.urlsafe_b64decode(cursor.encode()))
    except (ValueError, binascii.Error) as error:
        raise InvalidCursor("cursor is not valid") from error
    entry_id = loaded.get("id") if isinstance(loaded, dict) else None
    # bool is an int too; ids start at 1; BIGINT ends at 2**63 - 1.
    if (
        not isinstance(entry_id, int)
        or isinstance(entry_id, bool)
        or not 1 <= entry_id < 2**63
    ):
        raise InvalidCursor("cursor is not valid")
    return entry_id
