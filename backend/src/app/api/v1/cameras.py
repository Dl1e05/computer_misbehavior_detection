"""Cameras (SRS §8.3): everyone may look; only the Administrator changes them.

Never in a response: the source address (`source_ref`, which an RTSP URL can
carry a password in), the access settings, and the credentials reference
(`camera_secrets.secret_ref`). BE-FR-58: a camera password must never leave
the server, not even to the Administrator.
"""

import functools
import uuid
from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import SessionDep, require, save_refusal
from app.api.errors import ApiError, request_id_of
from app.auth.permissions import Permission
from app.db.models import Camera, User
from app.domain.camera import CameraSourceType, CameraStatus
from app.services import cameras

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


# Changes (Administrator only, SRS §10 row 4)

ManageCameras = Annotated[User, Depends(require(Permission.CAMERAS_MANAGE))]

# The ID ML events use: letters, digits, ".", "_", "-".
CODE_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"


def _no_nul(value: str) -> str:
    # Postgres text cannot hold U+0000: a 400, not a 500.
    if "\x00" in value:
        raise ValueError("text must not contain U+0000")
    return value


Name = Annotated[str, Field(min_length=1, max_length=200), AfterValidator(_no_nul)]
# Checked further by the service (no login inside, the right kind of address),
# so a refused source is audited. Length here: a limit for the table.
Source = Annotated[str, Field(min_length=1, max_length=2000)]
SecretRef = Annotated[str, Field(min_length=1, max_length=128)]


class CameraCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    code: Annotated[str, Field(pattern=CODE_PATTERN)]
    name: Name
    source_type: CameraSourceType
    source_ref: Source
    # The NAME of the variable holding the password in the media server's
    # environment (§14.4); never the password.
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


def _actor(user: User, request: Request) -> cameras.Actor:
    # Read now: a refusal's rollback expires the loaded user.
    return cameras.Actor(id=user.id, role=user.role, request_id=request_id_of(request))


async def _refuse(
    session: AsyncSession,
    failure: cameras.CameraChangeFailed,
    *,
    action: str,
    actor: cameras.Actor,
    camera_id: uuid.UUID | None = None,
    code: str | None = None,
) -> ApiError:
    await save_refusal(
        session,
        functools.partial(
            cameras.failed_entry,
            action=action,
            camera_id=camera_id,
            failure=failure,
            actor=actor,
            code=code,
        ),
        what="refused camera change",
        context=f"camera={camera_id or code} code={failure.code}",
    )
    details = (
        {"current_version": failure.current_version}
        if failure.current_version is not None
        else None
    )
    return ApiError(failure.status, failure.code, failure.message, details)


@router.post("", status_code=201)
async def create_camera(
    body: CameraCreate, request: Request, session: SessionDep, user: ManageCameras
) -> CameraOut:
    actor = _actor(user, request)
    new = cameras.NewCamera(
        code=body.code,
        name=body.name,
        source_type=body.source_type,
        source_ref=body.source_ref,
        secret_ref=body.secret_ref,
    )
    try:
        camera = await cameras.create(session, new, actor=actor)
    except cameras.CameraChangeFailed as failure:
        raise await _refuse(
            session, failure, action=cameras.CREATE, actor=actor, code=body.code
        ) from None
    out = camera_out(camera)  # before the commit, which expires the row
    await session.commit()
    return out


@router.patch("/{camera_id}")
async def update_camera(
    camera_id: uuid.UUID,
    body: CameraUpdate,
    request: Request,
    session: SessionDep,
    user: ManageCameras,
) -> CameraOut:
    actor = _actor(user, request)
    try:
        camera = await cameras.update(
            session,
            camera_id,
            expected_version=body.expected_version,
            changes=body.changes(),
            actor=actor,
        )
    except cameras.CameraChangeFailed as failure:
        raise await _refuse(
            session, failure, action=cameras.UPDATE, actor=actor, camera_id=camera_id
        ) from None
    out = camera_out(camera)
    await session.commit()
    return out
