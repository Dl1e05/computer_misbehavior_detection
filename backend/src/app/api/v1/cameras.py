"""Cameras (SRS §8.3).

Never in a response: the source address (`source_ref`, which an RTSP URL can
carry a password in), the access settings, and the credentials reference
(`camera_secrets.secret_ref`). BE-FR-58: a camera password must never leave
the server, not even to the Administrator.
"""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import SessionDep, require
from app.api.errors import ApiError
from app.auth.permissions import Permission
from app.db.models import Camera, User
from app.domain.camera import CameraSourceType, CameraStatus

router = APIRouter(prefix="/cameras", tags=["cameras"])

ViewCameras = Annotated[User, Depends(require(Permission.CAMERAS_VIEW))]


class CameraOut(BaseModel):
    id: uuid.UUID
    # The ID ML events use, e.g. "cam-02".
    code: str
    name: str
    source_type: CameraSourceType
    # Switched on by the Administrator (BE-FR-60).
    enabled: bool
    # The connection as the media server reports it (§13.3).
    status: CameraStatus
    last_seen_at: datetime | None
    # For a later change: sent back as expected_version (409 if stale).
    version: int


class CameraList(BaseModel):
    items: list[CameraOut]


class CameraStatusOut(BaseModel):
    """The connection only (ТЗ §3.3); `enabled` is in the camera list."""

    camera_id: uuid.UUID
    status: CameraStatus
    last_seen_at: datetime | None


def camera_out(camera: Camera) -> CameraOut:
    # Field by field, never model_validate(camera): a column added to Camera
    # later must not reach a response by itself.
    return CameraOut(
        id=camera.id,
        code=camera.code,
        name=camera.name,
        source_type=camera.source_type,
        enabled=camera.enabled,
        status=camera.status,
        last_seen_at=camera.last_seen_at,
        version=camera.version,
    )


@router.get("")
async def list_cameras(session: SessionDep, user: ViewCameras) -> CameraList:
    """Every camera, also disabled ones (shown as such), by code.

    No paging: a site has tens of cameras, not thousands.
    """
    cameras = await session.scalars(select(Camera).order_by(Camera.code))
    return CameraList(items=[camera_out(camera) for camera in cameras])


@router.get("/{camera_id}/status")
async def camera_status(
    camera_id: uuid.UUID, session: SessionDep, user: ViewCameras
) -> CameraStatusOut:
    camera = await session.get(Camera, camera_id)
    if camera is None:
        raise ApiError(404, "NOT_FOUND", "Camera not found.")
    return CameraStatusOut(
        camera_id=camera.id, status=camera.status, last_seen_at=camera.last_seen_at
    )
