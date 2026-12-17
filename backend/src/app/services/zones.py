"""Creating and changing zones (SRS §8.3, BE-FR-61, BE-FR-62).

One change is one transaction with its audit entry. Every saved change steps
the zone's version: ML reads zones with their version and must see that one
changed. Nothing here commits; the caller does.
"""

import uuid
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Camera, Zone
from app.domain.audit import AuditObjectType
from app.domain.zone import MAX_POINTS, MIN_POINTS, polygon_valid
from app.services.changes import (
    Actor,
    ChangeFailed,
    not_found,
    success_entry,
    version_changed,
)

CREATE = "zone.create"
UPDATE = "zone.update"

# The camera is not here: a zone drawn on one camera's picture means
# nothing on another's.
CHANGEABLE = frozenset({"name", "polygon", "active"})


async def create(
    session: AsyncSession,
    camera_id: uuid.UUID,
    *,
    name: str,
    polygon: list[list[float]],
    actor: Actor,
) -> Zone:
    """Adds the zone at version 1, or raises ChangeFailed. The caller commits."""
    if await session.get(Camera, camera_id) is None:
        raise not_found("Camera")
    _check_polygon(polygon)
    zone = Zone(camera_id=camera_id, name=name, polygon=polygon)
    session.add(zone)
    await session.flush()
    session.add(
        success_entry(
            CREATE,
            AuditObjectType.ZONE,
            zone.id,
            actor,
            camera_id=str(camera_id),
            points=len(polygon),
        )
    )
    await session.flush()
    return zone


async def update(
    session: AsyncSession,
    zone_id: uuid.UUID,
    *,
    expected_version: int,
    changes: dict[str, Any],
    actor: Actor,
) -> Zone:
    """Applies the changes, or raises ChangeFailed. The caller commits."""
    unknown = set(changes) - CHANGEABLE
    if unknown:
        raise ValueError(f"not changeable: {sorted(unknown)}")
    zone = await session.scalar(
        select(Zone)
        .where(Zone.id == zone_id)
        # Locked until commit: of two admins saving at once, the second
        # waits here and then finds the version changed.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if zone is None:
        raise not_found("Zone")
    if zone.version != expected_version:
        raise version_changed(zone.version, "zone")
    if "polygon" in changes:
        _check_polygon(changes["polygon"])

    changed = sorted(
        name for name, value in changes.items() if getattr(zone, name) != value
    )
    if not changed:
        return zone  # nothing new: no version step, no audit entry
    for name in changed:
        # A new list for the polygon: an in-place edit would not be saved.
        setattr(zone, name, changes[name])
    session.add(
        success_entry(
            UPDATE,
            AuditObjectType.ZONE,
            zone.id,
            actor,
            changed=changed,
            # Not secret, and the change that stops a zone: worth seeing in
            # the audit at a glance.
            active=zone.active if "active" in changed else None,
        )
    )
    await session.flush()
    return zone


def _check_polygon(polygon: list[list[float]]) -> None:
    if not polygon_valid(polygon):
        raise ChangeFailed(
            400,
            "INVALID_POLYGON",
            f"A zone needs {MIN_POINTS} to {MAX_POINTS} points [x, y] within 0..1 "
            "that enclose an area.",
        )
