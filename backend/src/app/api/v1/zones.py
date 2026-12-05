"""Zones of a camera (SRS §8.3): everyone may look; only the Administrator
changes them. A zone is a polygon of [x, y] points, fractions of the frame
(0..1), with a version that steps on every change (BE-FR-61, BE-FR-62).
"""

import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from app.api.changes import actor_of, refuse
from app.api.deps import SessionDep, require
from app.api.errors import not_found
from app.api.validators import StorableStr, trimmed
from app.auth.permissions import Permission
from app.db.models import Camera, User, Zone
from app.domain.audit import AuditObjectType
from app.domain.zone import MAX_POINTS
from app.services import zones
from app.services.changes import ChangeFailed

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
        polygon=zone.polygon,
        active=zone.active,
        version=zone.version,
    )


@router.get("/cameras/{camera_id}/zones")
async def list_zones(
    camera_id: uuid.UUID, session: SessionDep, user: ViewZones
) -> ZoneList:
    """The camera's zones, inactive ones too, by name."""
    if await session.get(Camera, camera_id) is None:
        raise not_found("Camera")
    found = await session.scalars(
        select(Zone).where(Zone.camera_id == camera_id).order_by(Zone.name, Zone.id)
    )
    return ZoneList(items=[zone_out(zone) for zone in found])


# Changes (Administrator only, SRS §10 row 5)

ManageZones = Annotated[User, Depends(require(Permission.ZONES_MANAGE))]

Name = Annotated[StorableStr, Field(max_length=200), AfterValidator(trimmed)]
# The shape only: pairs, and at most MAX_POINTS (a limit for the table). The
# values (within 0..1, real numbers, some area, at least 3 points) are the
# service's rule, so a refused polygon is audited (INVALID_POLYGON).
# Strict: real numbers only. Lax mode would quietly take true as 1.0 and
# "0.5" as 0.5; whole numbers (0, 1) still pass.
Coordinate = Annotated[float, Field(strict=True)]
Point = Annotated[list[Coordinate], Field(min_length=2, max_length=2)]
Polygon = Annotated[list[Point], Field(max_length=MAX_POINTS)]


class ZoneCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Name
    polygon: Polygon


class ZoneUpdate(BaseModel):
    """Only the fields sent are changed."""

    model_config = ConfigDict(extra="forbid")

    # The version the client saw: a different one gives 409 VERSION_CHANGED.
    expected_version: int
    name: Name | None = None
    polygon: Polygon | None = None
    active: bool | None = None

    @model_validator(mode="after")
    def _no_nulls(self) -> "ZoneUpdate":
        for name in ("name", "polygon", "active"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null")
        return self

    def changes(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.model_fields_set
            if name != "expected_version"
        }


@router.post("/cameras/{camera_id}/zones", status_code=201)
async def create_zone(
    camera_id: uuid.UUID,
    body: ZoneCreate,
    request: Request,
    session: SessionDep,
    user: ManageZones,
) -> ZoneOut:
    actor = actor_of(user, request)
    try:
        zone = await zones.create(
            session, camera_id, name=body.name, polygon=body.polygon, actor=actor
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=zones.CREATE,
            object_type=AuditObjectType.ZONE,
            object_id=None,
            actor=actor,
            camera_id=str(camera_id),
        ) from None
    out = zone_out(zone)
    await session.commit()
    return out


@router.patch("/zones/{zone_id}")
async def update_zone(
    zone_id: uuid.UUID,
    body: ZoneUpdate,
    request: Request,
    session: SessionDep,
    user: ManageZones,
) -> ZoneOut:
    actor = actor_of(user, request)
    try:
        zone = await zones.update(
            session,
            zone_id,
            expected_version=body.expected_version,
            changes=body.changes(),
            actor=actor,
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=zones.UPDATE,
            object_type=AuditObjectType.ZONE,
            object_id=zone_id,
            actor=actor,
        ) from None
    out = zone_out(zone)
    await session.commit()
    return out
