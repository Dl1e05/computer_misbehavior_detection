"""Creating and changing cameras (SRS §8.3, BE-FR-57..60).

One change is one transaction: the camera, its secret reference and the
audit entry are saved together or not at all. Nothing here commits; the
caller does.

The audit records WHICH fields changed, never the source or the secret
reference (BE-FR-58: not in logs either).
"""

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Camera, CameraSecret
from app.domain.audit import AuditObjectType, AuditResult, audit_context
from app.domain.camera import CameraSourceType, secret_ref_valid, source_problem
from app.domain.incident import Role

CREATE = "camera.create"
UPDATE = "camera.update"

# What a change may touch. `code` is not here: ML events name the camera by
# it, so changing it would orphan every event in flight.
CHANGEABLE = frozenset({"name", "source_type", "source_ref", "secret_ref", "enabled"})


class CameraChangeFailed(Exception):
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


@dataclass(frozen=True)
class Actor:
    id: uuid.UUID
    role: Role
    request_id: str | None


@dataclass(frozen=True)
class NewCamera:
    code: str
    name: str
    source_type: CameraSourceType
    source_ref: str
    secret_ref: str | None = None


async def create(session: AsyncSession, new: NewCamera, *, actor: Actor) -> Camera:
    """Adds the camera, or raises CameraChangeFailed. The caller commits."""
    _check_source(new.source_type, new.source_ref)
    _check_secret_ref(new.secret_ref)
    if await session.scalar(select(Camera.id).where(Camera.code == new.code)):
        raise _code_taken()
    camera = Camera(
        code=new.code,
        name=new.name,
        source_type=new.source_type,
        source_ref=new.source_ref,
    )
    try:
        # A savepoint: another admin adding the same code at the same moment
        # makes this one a 409, not a 500 that loses the whole transaction.
        async with session.begin_nested():
            session.add(camera)
            await session.flush()
    except IntegrityError:
        raise _code_taken() from None
    if new.secret_ref is not None:
        session.add(CameraSecret(camera_id=camera.id, secret_ref=new.secret_ref))
    session.add(
        _entry(
            CREATE,
            camera.id,
            actor,
            code=camera.code,
            source_type=camera.source_type.value,
            has_secret_ref=new.secret_ref is not None,
        )
    )
    await session.flush()
    return camera


async def update(
    session: AsyncSession,
    camera_id: uuid.UUID,
    *,
    expected_version: int,
    changes: dict[str, Any],
    actor: Actor,
) -> Camera:
    """Applies the changes, or raises CameraChangeFailed. The caller commits.

    `changes` holds only the fields the client sent; a `secret_ref` of None
    removes the reference.
    """
    unknown = set(changes) - CHANGEABLE
    if unknown:
        raise ValueError(f"not changeable: {sorted(unknown)}")
    camera = await session.scalar(
        select(Camera)
        .where(Camera.id == camera_id)
        # Locked until commit: of two admins saving at once, the second
        # waits here and then finds the version changed.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if camera is None:
        raise CameraChangeFailed(404, "NOT_FOUND", "Camera not found.")
    if camera.version != expected_version:
        raise CameraChangeFailed(
            409,
            "VERSION_CHANGED",
            "The camera was changed by someone else.",
            current_version=camera.version,
        )
    source_type = changes.get("source_type", camera.source_type)
    source_ref = changes.get("source_ref", camera.source_ref)
    if "source_type" in changes or "source_ref" in changes:
        # Together: a new type must suit the address kept, and the other way.
        _check_source(source_type, source_ref)
    if "secret_ref" in changes:
        _check_secret_ref(changes["secret_ref"])

    changed = sorted(
        name
        for name, value in changes.items()
        if name != "secret_ref" and getattr(camera, name) != value
    )
    for name in changed:
        setattr(camera, name, changes[name])
    if "secret_ref" in changes and await _set_secret_ref(
        session, camera.id, changes["secret_ref"]
    ):
        changed = sorted([*changed, "secret_ref"])
    if not changed:
        return camera  # nothing new: no version step, no audit entry
    if changed == ["secret_ref"]:
        # The reference lives in its own table; the camera's version still
        # steps, so every saved change shows in it.
        camera.updated_at = func.now()
    session.add(
        _entry(
            UPDATE,
            camera.id,
            actor,
            changed=changed,
            # Not secret, and the one change that stops a camera: worth
            # seeing in the audit at a glance.
            enabled=camera.enabled if "enabled" in changed else None,
        )
    )
    await session.flush()
    return camera


async def _set_secret_ref(
    session: AsyncSession, camera_id: uuid.UUID, secret_ref: str | None
) -> bool:
    """Sets or removes the camera's secret reference; True if it changed."""
    stored = await session.get(CameraSecret, camera_id, with_for_update=True)
    current = stored.secret_ref if stored is not None else None
    if current == secret_ref:
        return False
    if secret_ref is None:
        await session.execute(
            delete(CameraSecret).where(CameraSecret.camera_id == camera_id)
        )
    elif stored is None:
        session.add(CameraSecret(camera_id=camera_id, secret_ref=secret_ref))
    else:
        stored.secret_ref = secret_ref
    return True


def _check_source(source_type: CameraSourceType, source_ref: str) -> None:
    problem = source_problem(source_type, source_ref)
    if problem is not None:
        # The message never repeats the address: it may hold a password.
        raise CameraChangeFailed(
            400, problem.value, "The camera source is not accepted."
        )


def _check_secret_ref(secret_ref: str | None) -> None:
    if secret_ref is not None and not secret_ref_valid(secret_ref):
        raise CameraChangeFailed(
            400,
            "INVALID_SECRET_REF",
            "secret_ref must name a variable, e.g. CAM_LOBBY_PASSWORD, "
            "not hold a password.",
        )


def _code_taken() -> CameraChangeFailed:
    return CameraChangeFailed(409, "CODE_TAKEN", "A camera with this code exists.")


def _entry(
    action: str, camera_id: uuid.UUID, actor: Actor, **context: Any
) -> AuditEntry:
    return AuditEntry(
        actor_id=actor.id,
        actor_role=actor.role,
        action=action,
        object_type=AuditObjectType.CAMERA,
        object_id=str(camera_id),
        result=AuditResult.SUCCESS,
        access_context=audit_context(actor.request_id, **context),
    )


def failed_entry(
    *,
    action: str,
    camera_id: uuid.UUID | None,
    failure: CameraChangeFailed,
    actor: Actor,
    code: str | None = None,
) -> AuditEntry:
    """The audit entry of a refused change: DENIED for an unknown camera,
    FAILED for a rule (bad source, stale version, code taken)."""
    return AuditEntry(
        actor_id=actor.id,
        actor_role=actor.role,
        action=action,
        object_type=AuditObjectType.CAMERA,
        object_id=str(camera_id) if camera_id is not None else None,
        result=AuditResult.DENIED
        if failure.status in (403, 404)
        else AuditResult.FAILED,
        reason=failure.code,
        access_context=audit_context(actor.request_id, code=code),
    )
