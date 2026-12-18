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

Logs name the camera code and what was done, never the source.
"""

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.archive.media import MediaServer, MediaServerError
from app.db.models import Camera
from app.domain.media_paths import needs_change, path_config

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


async def sync_cameras(session: AsyncSession, media: MediaServer) -> SyncResult:
    """Brings every camera's path in step. Raises MediaServerError if the
    media server cannot be asked at all; one path failing is counted and
    the rest go on."""
    cameras = (await session.scalars(select(Camera).order_by(Camera.code))).all()
    current = await media.path_configs()
    result = SyncResult()
    for camera in cameras:
        await _apply(media, camera, current.get(camera.code), result)
    return result


async def sync_camera(
    session: AsyncSession, media: MediaServer, camera_id: uuid.UUID
) -> SyncResult:
    """Brings one camera's path in step, as saved now (read again, so the
    latest of two quick changes wins)."""
    result = SyncResult()
    camera = await session.scalar(
        select(Camera)
        .where(Camera.id == camera_id)
        .execution_options(populate_existing=True)
    )
    if camera is None:
        return result
    await _apply(media, camera, await media.path_config(camera.code), result)
    return result


async def _apply(
    media: MediaServer,
    camera: Camera,
    current: dict[str, Any] | None,
    result: SyncResult,
) -> None:
    desired = path_config(camera.source_type, camera.source_ref)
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
        elif needs_change(current, desired):
            await media.replace_path(camera.code, desired)
            result.replaced += 1
            logger.info("media path of camera %s updated", camera.code)
    except MediaServerError as error:
        result.failed += 1
        logger.warning("media path of camera %s not synced: %s", camera.code, error)
