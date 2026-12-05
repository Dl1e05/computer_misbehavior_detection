"""Zones of a camera (SRS §8.3): everyone may look; only the Administrator
changes them. A zone is a polygon of [x, y] points, fractions of the frame
(0..1), with a version that steps on every change (BE-FR-61, BE-FR-62).
"""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import SessionDep, require
from app.api.errors import ApiError
from app.auth.permissions import Permission
from app.db.models import Camera, User, Zone

router = APIRouter(tags=["zones"])

ViewZones = Annotated[User, Depends(require(Permission.ZONES_VIEW))]


class ZoneOut(BaseModel):
    id: uuid.UUID
    camera_id: uuid.UUID
    name: str
    # [[x, y], ...], fractions of the frame (0..1).
    polygon: list[list[float]]
    # Switched off zones are kept (and listed): an incident may refer to one.
    active: bool
    # For a later change: sent back as expected_version (409 if stale).
    version: int


class ZoneList(BaseModel):
    items: list[ZoneOut]


def zone_out(zone: Zone) -> ZoneOut:
    # Field by field: a column added to Zone later must not leave by itself.
    return ZoneOut(
        id=zone.id,
        camera_id=zone.camera_id,
        name=zone.name,
        polygon=[list(point) for point in zone.polygon],
        active=zone.active,
        version=zone.version,
    )


def camera_not_found() -> ApiError:
    return ApiError(404, "NOT_FOUND", "Camera not found.")


@router.get("/cameras/{camera_id}/zones")
async def list_zones(
    camera_id: uuid.UUID, session: SessionDep, user: ViewZones
) -> ZoneList:
    """The camera's zones, inactive ones too, by name."""
    if await session.get(Camera, camera_id) is None:
        raise camera_not_found()
    found = await session.scalars(
        select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.name, Zone.id)
    )
    return ZoneList(items=[zone_out(zone) for zone in found])
