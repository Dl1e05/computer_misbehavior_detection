"""What every Administrator change shares: who made it, how it is refused,
and its audit entries (cameras, zones; later users, Face DB).

A change is one transaction with its audit entry. A refused change saves
nothing but its own entry: DENIED for an object that is not there (or not
allowed), FAILED for a rule (bad value, stale version, name taken).
"""

import uuid
from dataclasses import dataclass
from typing import Any

from app.db.models import AuditEntry
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.incident import Role


@dataclass(frozen=True)
class Actor:
    id: uuid.UUID
    role: Role
    request_id: str | None


class ChangeFailed(Exception):
    """The change was refused; nothing was saved."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        *,
        current_version: int | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.current_version = current_version


def not_found(what: str) -> ChangeFailed:
    return ChangeFailed(404, "NOT_FOUND", f"{what} not found.")


def version_changed(current_version: int, what: str) -> ChangeFailed:
    # The client saved from an old copy: someone else changed it since
    # (SRS §8.1). It gets the current version to reload with.
    return ChangeFailed(
        409,
        "VERSION_CHANGED",
        f"The {what} was changed by someone else.",
        current_version=current_version,
    )


def success_entry(
    action: str,
    object_type: AuditObjectType,
    object_id: uuid.UUID | str,
    actor: Actor,
    **context: Any,
) -> AuditEntry:
    return AuditEntry(
        actor_id=actor.id,
        actor_role=actor.role,
        action=action,
        object_type=object_type,
        object_id=str(object_id),
        result=AuditResult.SUCCESS,
        access_context=audit_context(actor.request_id, **context),
    )


def failed_entry(
    *,
    action: str,
    object_type: AuditObjectType,
    object_id: uuid.UUID | str | None,
    failure: ChangeFailed,
    actor: Actor,
    **context: Any,
) -> AuditEntry:
    denied = failure.status in (403, 404)
    return AuditEntry(
        actor_id=actor.id,
        actor_role=actor.role,
        action=action,
        object_type=object_type,
        object_id=str(object_id) if object_id is not None else None,
        result=AuditResult.DENIED if denied else AuditResult.FAILED,
        reason=failure.code,
        access_context=audit_context(actor.request_id, **context),
    )
