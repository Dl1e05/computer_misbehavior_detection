"""What the ML module reads (SRS §8.3, BE-FR-63): enabled cameras and their
active zones. For the ML service only (SVC-ML), never a user.

The field names are the ML team's own (their configs/zones.json), so their
code reads this as it reads that file: `camera_id` is the camera's code, the
ID their events send. No source addresses: video reaches ML through the
media server, and an address can hold a password (BE-FR-58).
"""

import uuid

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import and_, select

from app.api.deps import SessionDep, require_ml_service
from app.db.models import Camera, Zone

router = APIRouter(prefix="/ml", tags=["ml"])

# On each route, not the router: the route test checks every route's own
# dependencies (default deny, SRS §14.2).
MlService = [Depends(require_ml_service)]


class MlCameraOut(BaseModel):
    camera_id: str
    name: str


class MlZoneOut(BaseModel):
    zone_id: uuid.UUID
    camera_id: str
    polygon: list[list[float]]
    # Steps on every change: ML reloads a zone whose version it has not seen.
    version: int
    active: bool
    name: str


class MlCamerasZones(BaseModel):
    cameras: list[MlCameraOut]
    zones: list[MlZoneOut]


@router.get("/cameras-zones", dependencies=MlService)
async def cameras_zones(session: SessionDep) -> MlCamerasZones:
    """Enabled cameras, and the active zones of those cameras only.

    One query: cameras and zones from the same moment. Two queries would
    each see the database as it is then, so a camera switched on in between
    would bring zones without their camera.
    """
    rows = await session.execute(
        select(Camera.code, Camera.name, Zone)
        .outerjoin(Zone, and_(Zone.camera_id == Camera.id, Zone.active))
        .where(Camera.enabled)
        # Zones grouped by camera code, the same order as `cameras`.
        .order_by(Camera.code, Zone.name, Zone.id)
    )
    cameras: list[MlCameraOut] = []
    zones: list[MlZoneOut] = []
    for code, name, zone in rows:
        if not cameras or cameras[-1].camera_id != code:
            cameras.append(MlCameraOut(camera_id=code, name=name))
        if zone is not None:  # a camera without active zones
            zones.append(
                MlZoneOut(
                    zone_id=zone.id,
                    camera_id=code,
                    polygon=zone.polygon,
                    version=zone.version,
                    active=zone.active,
                    name=zone.name,
                )
            )
    return MlCamerasZones(cameras=cameras, zones=zones)
