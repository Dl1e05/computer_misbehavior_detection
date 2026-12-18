"""Cameras (SRS §8.3): everyone may look; only the Administrator changes them.

Never in a response: the source address (`source_ref`, which an RTSP URL can
carry a password in), the access settings, and the credentials reference
(`camera_secrets.secret_ref`). BE-FR-58: a camera password must never leave
the server, not even to the Administrator.
"""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select

from app.api.changes import actor_of, refuse
from app.api.deps import SessionDep, require
from app.api.errors import not_found
from app.api.validators import StorableStr, trimmed
from app.archive.media import MediaServer, MediaServerError
from app.auth.permissions import Permission
from app.db.models import Camera, User
from app.domain.audit import AuditObjectType
from app.domain.camera import CameraSourceType, CameraStatus
from app.services import cameras
from app.services.changes import ChangeFailed
from app.services.media_sync import apply_camera, load_camera

logger = logging.getLogger(__name__)

# The media server gets this long after a camera change; then the archive
# worker's minute-by-minute sync takes over (services.media_sync).
MEDIA_SYNC_TIMEOUT = 3.0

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
    found = await session.scalars(select(Camera).order_by(Camera.code))
    return CameraList(items=[camera_out(camera) for camera in found])


@router.get("/{camera_id}/status")
async def camera_status(
    camera_id: uuid.UUID, session: SessionDep, user: ViewCameras
) -> CameraStatusOut:
    camera = await session.get(Camera, camera_id)
    if camera is None:
        raise not_found("Camera")
    return CameraStatusOut(
        camera_id=camera.id, status=camera.status, last_seen_at=camera.last_seen_at
    )


# Changes (Administrator only, SRS §10 row 4)

ManageCameras = Annotated[User, Depends(require(Permission.CAMERAS_MANAGE))]

# The ID ML events use: letters, digits, ".", "_", "-".
CODE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"


Name = Annotated[StorableStr, Field(max_length=200), AfterValidator(trimmed)]
# Here only its length (a limit for the table). Whether it may be stored at
# all (no login inside, the right kind of address) is the service's rule, so
# that refusal is audited. A malformed body (a 400 VALIDATION_ERROR, as
# anywhere in this API) is not.
Source = Annotated[str, Field(min_length=1, max_length=2000)]
SecretRef = Annotated[str, Field(min_length=1, max_length=128)]


class CameraCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Annotated[str, Field(pattern=CODE_PATTERN)]
    name: Name
    source_type: CameraSourceType
    source_ref: Source
    # The NAME of the variable holding the camera's "login:password" in the
    # backend's environment (§14.4), CAM_...; never the password.
    secret_ref: SecretRef | None = None


class CameraUpdate(BaseModel):
    """Only the fields sent are changed. `secret_ref: null` removes it."""

    model_config = ConfigDict(extra="forbid")

    # The version the client saw: a different one gives 409 VERSION_CHANGED
    # instead of overwriting someone else's change (§8.1).
    expected_version: int
    name: Name | None = None
    source_type: CameraSourceType | None = None
    source_ref: Source | None = None
    secret_ref: SecretRef | None = None
    enabled: bool | None = None

    @model_validator(mode="after")
    def _null_only_for_secret_ref(self) -> "CameraUpdate":
        for name in ("name", "source_type", "source_ref", "enabled"):
            if name in self.model_fields_set and getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null")
        return self

    def changes(self) -> dict[str, Any]:
        return {
            name: getattr(self, name)
            for name in self.model_fields_set
            if name != "expected_version"
        }


@router.post("", status_code=201)
async def create_camera(
    body: CameraCreate, request: Request, session: SessionDep, user: ManageCameras
) -> CameraOut:
    actor = actor_of(user, request)
    new = cameras.NewCamera(
        code=body.code,
        name=body.name,
        source_type=body.source_type,
        source_ref=body.source_ref,
        secret_ref=body.secret_ref,
    )
    try:
        camera = await cameras.create(session, new, actor=actor)
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=cameras.CREATE,
            object_type=AuditObjectType.CAMERA,
            object_id=None,
            actor=actor,
            code=body.code,
        ) from None
    out = camera_out(camera)
    await session.commit()
    await sync_to_media_server(request, session, camera.id, force_logins=False)
    return out


@router.patch("/{camera_id}")
async def update_camera(
    camera_id: uuid.UUID,
    body: CameraUpdate,
    request: Request,
    session: SessionDep,
    user: ManageCameras,
) -> CameraOut:
    actor = actor_of(user, request)
    try:
        camera = await cameras.update(
            session,
            camera_id,
            expected_version=body.expected_version,
            changes=body.changes(),
            actor=actor,
        )
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=cameras.UPDATE,
            object_type=AuditObjectType.CAMERA,
            object_id=camera_id,
            actor=actor,
        ) from None
    out = camera_out(camera)
    await session.commit()
    await sync_to_media_server(
        request,
        session,
        camera.id,
        # A login change cannot be seen by comparing (media_sync); a new
        # name needs no rewrite, which would restart the camera's stream.
        force_logins=bool(body.model_fields_set & PATH_FIELDS),
    )
    return out


# What a camera's media server path depends on.
PATH_FIELDS = frozenset({"source_type", "source_ref", "secret_ref", "enabled"})


async def sync_to_media_server(
    request: Request, session: SessionDep, camera_id: uuid.UUID, *, force_logins: bool
) -> None:
    """Gives the saved change to the media server now, if it answers.

    After the commit, and never an error: the change is saved, and the
    archive worker syncs every camera each minute anyway. Only the media
    server's part has a time limit: cancelling a database query would
    leave the request's session in doubt.
    """
    media: MediaServer | None = getattr(request.app.state, "media_server", None)
    if media is None:
        return
    try:
        camera = await load_camera(session, camera_id)
        if camera is None:
            return
        await asyncio.wait_for(
            apply_camera(media, camera, force_logins=force_logins), MEDIA_SYNC_TIMEOUT
        )
    except (MediaServerError, TimeoutError) as error:
        logger.warning(
            "camera %s not synced to the media server now (%s); the archive "
            "worker will",
            camera_id,
            type(error).__name__,
        )
    except Exception:
        logger.exception("camera %s: media server sync failed", camera_id)
