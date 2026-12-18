"""Keeps the media server's paths in step with the cameras (SRS §12.2, D-05).

The database is the source of truth: an enabled camera has a path named by
its code, pulling or playing its source (domain.media_paths); a disabled
one has none. Paths that are not cameras (static ones of mediamtx.yml,
such as a test stream) are never touched.

Two ways in:
- sync_camera, right after the API saves a change: the camera works in
  seconds. Best effort: a media server that is down is not an error there.
- sync_cameras, from the archive worker every minute: repairs whatever the
  first missed, and every path after a media server restart (paths added
  through its API are not kept across one).

A stream camera with a login (camera_secrets.secret_ref) gets it from the
backend's environment (domain.camera_logins). If it is missing or
malformed, the camera's path is left as it is and the sync counts it as
failed: changing a working camera to one with no login would only stop it.

The media server never shows a login back, so a new password cannot be
seen by comparing. Such paths are written again when a change may have
come (force_logins): after the API saved a change to the camera, and on
the archive worker's first sync after it starts (a new stand/cameras.env
needs a restart of both, as any environment does).

Logs name the camera code and what was done, never the source, the
variable's name or the password.
"""

import logging
import os
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.archive.media import MediaServer, MediaServerError
from app.db.models import Camera, CameraSecret
from app.domain.camera import CameraSourceType
from app.domain.camera_logins import CameraLogin, LoginProblem, read_login
from app.domain.media_paths import has_login, needs_change, path_config

logger = logging.getLogger(__name__)


@dataclass
class SyncResult:
    added: int = 0
    replaced: int = 0
    deleted: int = 0
    failed: int = 0

    @property
    def changed(self) -> int:
        return self.added + self.replaced + self.deleted


async def sync_cameras(
    session: AsyncSession,
    media: MediaServer,
    environ: Mapping[str, str] | None = None,
    *,
    force_logins: bool = False,
) -> SyncResult:
    """Brings every camera's path in step. Raises MediaServerError if the
    media server cannot be asked at all; one path failing is counted and
    the rest go on."""
    cameras = (await session.scalars(select(Camera).order_by(Camera.code))).all()
    refs = {
        camera_id: ref
        for camera_id, ref in await session.execute(
            select(CameraSecret.camera_id, CameraSecret.secret_ref)
        )
    }
    current = await media.path_configs()
    result = SyncResult()
    for camera in cameras:
        await _apply(
            media,
            camera,
            refs.get(camera.id),
            current.get(camera.code),
            result,
            os.environ if environ is None else environ,
            force_logins=force_logins,
        )
    return result


async def sync_camera(
    session: AsyncSession,
    media: MediaServer,
    camera_id: uuid.UUID,
    environ: Mapping[str, str] | None = None,
    *,
    force_logins: bool = True,
) -> SyncResult:
    """Brings one camera's path in step, as saved now (read again, so the
    latest of two quick changes wins). After a change: a path with a login
    is written again by default, as the change may be its password."""
    result = SyncResult()
    camera = await session.scalar(
        select(Camera)
        .where(Camera.id == camera_id)
        .execution_options(populate_existing=True)
    )
    if camera is None:
        return result
    ref = await session.scalar(
        select(CameraSecret.secret_ref).where(CameraSecret.camera_id == camera_id)
    )
    await _apply(
        media,
        camera,
        ref,
        await media.path_config(camera.code),
        result,
        os.environ if environ is None else environ,
        force_logins=force_logins,
    )
    return result


async def _apply(
    media: MediaServer,
    camera: Camera,
    secret_ref: str | None,
    current: dict[str, Any] | None,
    result: SyncResult,
    environ: Mapping[str, str],
    *,
    force_logins: bool,
) -> None:
    login: CameraLogin | None = None
    if camera.enabled and secret_ref and camera.source_type is CameraSourceType.RTSP:
        found = read_login(secret_ref, environ)
        if isinstance(found, LoginProblem):
            result.failed += 1
            # The problem only: the variable's name is not logged either.
            logger.warning(
                "media path of camera %s not synced: its login is unusable (%s)",
                camera.code,
                found,
            )
            return
        login = found
    desired = path_config(camera.source_type, camera.source_ref, login)
    try:
        if not camera.enabled:
            if current is not None:
                await media.delete_path(camera.code)
                result.deleted += 1
                logger.info("media path of camera %s removed (disabled)", camera.code)
        elif current is None:
            await media.add_path(camera.code, desired)
            result.added += 1
            logger.info("media path of camera %s added", camera.code)
        elif needs_change(current, desired) or (force_logins and has_login(desired)):
            await media.replace_path(camera.code, desired)
            result.replaced += 1
            logger.info("media path of camera %s updated", camera.code)
    except MediaServerError as error:
        result.failed += 1
        logger.warning("media path of camera %s not synced: %s", camera.code, error)
