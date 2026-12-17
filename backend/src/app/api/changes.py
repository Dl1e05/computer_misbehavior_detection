"""The endpoint side of an Administrator change (see services/changes.py)."""

import functools
import uuid
from typing import Any

from fastapi import Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import save_refusal
from app.api.errors import ApiError, request_id_of
from app.db.models import User
from app.domain.audit import AuditObjectType
from app.services.changes import Actor, ChangeFailed, failed_entry


def actor_of(user: User, request: Request) -> Actor:
    # Read now: a refusal's rollback expires the loaded user.
    return Actor(id=user.id, role=user.role, request_id=request_id_of(request))


async def refuse(
    session: AsyncSession,
    failure: ChangeFailed,
    *,
    action: str,
    object_type: AuditObjectType,
    object_id: uuid.UUID | str | None,
    actor: Actor,
    **context: Any,
) -> ApiError:
    """Saves the refusal's audit entry; gives the error to raise."""
    await save_refusal(
        session,
        # partial, not a lambda: it captures `failure` now. Python deletes an
        # `except ... as` name when the block ends.
        functools.partial(
            failed_entry,
            action=action,
            object_type=object_type,
            object_id=object_id,
            failure=failure,
            actor=actor,
            **context,
        ),
        what=f"refused {action}",
        # The extra details too (e.g. the code of a camera not yet created):
        # without them a lost entry could not be traced. Never secrets here.
        context=" ".join(
            [
                f"{object_type.value}={object_id}",
                *(f"{key}={value}" for key, value in context.items()),
                f"reason={failure.code}",
            ]
        ),
    )
    details = dict(failure.details or {})
    if failure.current_version is not None:
        details["current_version"] = failure.current_version
    return ApiError(failure.status, failure.code, failure.message, details or None)
