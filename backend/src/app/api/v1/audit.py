"""The Audit Log, read only (SRS §8.9, §10 rows 21-23, BE-FR-76).

Every role may ask; what comes back depends on the role (see
services/audit_queries.py): one's own entries, and for the Head of
Security every incident and identification entry. No endpoint writes or
deletes an entry (row 24).
"""

import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query
from pydantic import AwareDatetime, BaseModel

from app.api.deps import SessionDep, require
from app.api.errors import validation_error
from app.api.validators import StorableStr
from app.auth.permissions import Permission
from app.db.models import User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role
from app.services import audit_queries
from app.services.audit_queries import AuditFilters, Viewer
from app.services.paging import DEFAULT_LIMIT, MAX_LIMIT, InvalidCursor

router = APIRouter(prefix="/audit", tags=["audit"])

# Any one is enough: the same permissions decide, entry by entry, what the
# search returns (audit_queries.visible_to).
ViewAudit = Annotated[
    User,
    Depends(
        require(
            Permission.AUDIT_VIEW_OWN,
            Permission.AUDIT_VIEW_INCIDENTS,
            Permission.AUDIT_VIEW_IDENTIFICATION,
        )
    ),
]


class AuditEntryOut(BaseModel):
    id: int
    occurred_at: datetime
    # None: the system (an ML event, a timer).
    actor_id: uuid.UUID | None
    # The user's login now, not at the time; None: system or deleted user.
    actor_login: str | None
    # The role at the time of the action.
    actor_role: Role | None
    action: str
    object_type: AuditObjectType
    object_id: str | None
    result: AuditResult
    reason: str | None
    # Request id, permission, path...; never personal data.
    access_context: dict[str, Any]


class AuditPageOut(BaseModel):
    # Newest first in insert order; occurred_at is when the action's
    # transaction started, so near-simultaneous actions may show slightly
    # out of time order.
    items: list[AuditEntryOut]
    # Pass it back to get the next page; None: this was the last one.
    next_cursor: str | None


@router.get("")
async def audit(
    session: SessionDep,
    user: ViewAudit,
    actor: uuid.UUID | None = None,
    action: Annotated[StorableStr | None, Query(max_length=128)] = None,
    object_type: AuditObjectType | None = None,
    object_id: Annotated[StorableStr | None, Query(max_length=128)] = None,
    # "from" is a Python keyword, so the parameter has another name.
    occurred_from: Annotated[AwareDatetime | None, Query(alias="from")] = None,
    occurred_to: Annotated[AwareDatetime | None, Query(alias="to")] = None,
    result: AuditResult | None = None,
    limit: Annotated[int, Query(ge=1, le=MAX_LIMIT)] = DEFAULT_LIMIT,
    cursor: Annotated[str | None, Query(max_length=512)] = None,
) -> AuditPageOut:
    """Newest first; only the entries this role may see."""
    if occurred_from and occurred_to and occurred_from > occurred_to:
        raise validation_error(["query.from", "query.to"])
    filters = AuditFilters(
        actor_id=actor,
        action=action,
        object_type=object_type,
        object_id=object_id,
        occurred_from=occurred_from,
        occurred_to=occurred_to,
        result=result,
    )
    try:
        page = await audit_queries.search(
            session,
            Viewer(id=user.id, role=user.role),
            filters,
            limit=limit,
            cursor=cursor,
        )
    except InvalidCursor:
        raise validation_error(["query.cursor"]) from None
    # Field by field: a column added to the table later must not reach a
    # response by itself.
    return AuditPageOut(
        items=[
            AuditEntryOut(
                id=row.entry.id,
                occurred_at=row.entry.occurred_at,
                actor_id=row.entry.actor_id,
                actor_login=row.actor_login,
                actor_role=row.entry.actor_role,
                action=row.entry.action,
                object_type=row.entry.object_type,
                object_id=row.entry.object_id,
                result=row.entry.result,
                reason=row.entry.reason,
                access_context=row.entry.access_context,
            )
            for row in page.rows
        ],
        next_cursor=page.next_cursor,
    )
