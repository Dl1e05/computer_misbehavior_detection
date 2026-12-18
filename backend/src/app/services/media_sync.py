"""Keeps the media server's paths in step with the cameras (SRS §12.2, D-05).

The database is the source of truth: an enabled camera has a path named by
its code, pulling or playing its source (domain.media_paths); a disabled
one has none. Paths that are not cameras (static ones of mediamtx.yml,
such as a test stream) are never touched, and a camera named like one
(domain.media_paths.RESERVED_PATHS, refused when created) is skipped.

Two ways in:
- after the API saves a change: load_camera reads the camera, then
  apply_camera brings its path in step, so the camera works in seconds.
  Best effort: a media server that is down is not an error there. The
  read comes first so that a time limit put on the media server's part
  never cancels a database query.
- sync_cameras, from the archive worker every minute: repairs whatever the
  first missed, and every path after a media server restart (paths added
  through its API are not kept across one). Before it writes a path it
  reads that camera again, so a change the API just made is not undone by
  the worker's older copy. It stops after its time budget, leaving the
  rest for the next sync, so a slow media server cannot hold up the
  clips.

A camera is left as it is, and counted as failed, when it cannot be set up
safely: a login that is missing or malformed (changing a working camera to
one with no login would only stop it), or a source no longer accepted
(rows saved before the rules of camera.source_problem; a file's path goes
into a command line).

The media server never shows a login back, so a new password cannot be
seen by comparing. Such paths are written again when a change may have
come (force_logins): after the API saved a change to the camera's source,
login or state, and in the archive worker after it starts (a new
stand/cameras.env needs a restart of both, as any environment does), until
each of them was written once.

Logs name the camera code and what was done, never the source, the
variable's name or the password.
"""

import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from sqlalchemy import Select, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.archive.media import MediaServer, MediaServerError
from app.db.models import Camera, CameraSecret
from app.domain.camera import CameraSourceType, source_problem
from app.domain.camera_logins import CameraLogin, LoginProblem, read_login
from app.domain.media_paths import has_login, needs_change, path_config, path_reserved

logger = logging.getLogger(__name__)


@dataclass
class SyncResult:
    added: int = 0
    replaced: int = 0
    deleted: int = 0
    failed: int = 0
    # Cameras whose path may still be out of step: failed, or not reached
    # within the time budget.
    unfinished: set[uuid.UUID] = field(default_factory=set)

    @property
    def changed(self) -> int:
        return self.added + self.replaced + self.deleted


@dataclass(frozen=True)
class CameraPath:
    """What the sync needs of a camera, as read from the database."""

    id: uuid.UUID
    code: str
    enabled: bool
    source_type: CameraSourceType
    # No login inside: camera.source_problem refuses one.
    source_ref: str
    secret_ref: str | None


class _Step(StrEnum):
    NONE = "none"
    ADD = "add"
    REPLACE = "replace"
    DELETE = "delete"
    REFUSE = "refuse"


@dataclass(frozen=True)
class _Plan:
    step: _Step
    # May hold the camera's password.
    config: dict[str, Any] = field(default_factory=dict, repr=False)
    problem: str = ""


def _camera_paths() -> Select[uuid.UUID, str, bool, CameraSourceType, str, str | None]:
    return (
        select(
            Camera.id,
            Camera.code,
            Camera.enabled,
            Camera.source_type,
            Camera.source_ref,
            CameraSecret.secret_ref,
        )
        .outerjoin(CameraSecret, CameraSecret.camera_id == Camera.id)
        .order_by(Camera.code)
    )


async def load_camera(session: AsyncSession, camera_id: uuid.UUID) -> CameraPath | None:
    """The camera as committed now (columns, not the session's cached
    object, so the latest of two quick changes wins)."""
    row = (
        await session.execute(_camera_paths().where(Camera.id == camera_id))
    ).one_or_none()
    return None if row is None else CameraPath(*row)


async def apply_camera(
    media: MediaServer,
    camera: CameraPath,
    environ: Mapping[str, str] | None = None,
    *,
    force_logins: bool = True,
) -> SyncResult:
    """Brings one camera's path in step; no database use. After a change a
    path with a login is written again by default: the change may be its
    password."""
    result = SyncResult()
    plan = _plan(
        camera,
        await media.path_config(camera.code),
        os.environ if environ is None else environ,
        force_logins=force_logins,
    )
    await _execute(media, camera, plan, result)
    return result


async def sync_camera(
    session: AsyncSession,
    media: MediaServer,
    camera_id: uuid.UUID,
    environ: Mapping[str, str] | None = None,
    *,
    force_logins: bool = True,
) -> SyncResult:
    """load_camera then apply_camera."""
    camera = await load_camera(session, camera_id)
    if camera is None:
        return SyncResult()
    return await apply_camera(media, camera, environ, force_logins=force_logins)


async def sync_cameras(
    session: AsyncSession,
    media: MediaServer,
    environ: Mapping[str, str] | None = None,
    *,
    force_logins: bool | Set[uuid.UUID] = False,
    budget: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> SyncResult:
    """Brings every camera's path in step. Raises MediaServerError if the
    media server cannot be asked at all; one path failing is counted and
    the rest go on.

    force_logins: True for every camera, or the IDs of those to force.
    budget: seconds, checked between cameras; the ones not reached are
    left unfinished.
    """
    environ = os.environ if environ is None else environ
    cameras: Sequence[CameraPath] = [
        CameraPath(*row) for row in await session.execute(_camera_paths())
    ]
    current = await media.path_configs()
    started = clock()
    result = SyncResult()
    for index, camera in enumerate(cameras):
        if budget is not None and clock() - started >= budget:
            left = cameras[index:]
            result.unfinished.update(c.id for c in left)
            logger.warning(
                "camera path sync stopped after %.0fs; %d cameras left for the "
                "next one",
                clock() - started,
                len(left),
            )
            break
        force = (
            force_logins
            if isinstance(force_logins, bool)
            else camera.id in force_logins
        )
        plan = _plan(camera, current.get(camera.code), environ, force_logins=force)
        if plan.step in (_Step.ADD, _Step.REPLACE, _Step.DELETE):
            # Read again just before writing: the API may have changed it
            # since the list above.
            fresh = await load_camera(session, camera.id)
            if fresh is None:
                continue
            camera = fresh
            plan = _plan(camera, current.get(camera.code), environ, force_logins=force)
        await _execute(media, camera, plan, result)
    return result


def _plan(
    camera: CameraPath,
    current: dict[str, Any] | None,
    environ: Mapping[str, str],
    *,
    force_logins: bool,
) -> _Plan:
    if path_reserved(camera.code):
        # Disabled, it would even delete the media server's own path.
        return _Plan(_Step.REFUSE, problem="its code is a media server path of its own")
    if not camera.enabled:
        return _Plan(_Step.NONE if current is None else _Step.DELETE)
    if source_problem(camera.source_type, camera.source_ref) is not None:
        return _Plan(_Step.REFUSE, problem="its source is not accepted")
    login: CameraLogin | None = None
    if camera.secret_ref and camera.source_type is CameraSourceType.RTSP:
        found = read_login(camera.secret_ref, environ)
        if isinstance(found, LoginProblem):
            # The problem only: the variable's name is not logged either.
            return _Plan(_Step.REFUSE, problem=f"its login is unusable ({found})")
        login = found
    desired = path_config(camera.source_type, camera.source_ref, login)
    if current is None:
        return _Plan(_Step.ADD, desired)
    if needs_change(current, desired) or (force_logins and has_login(desired)):
        return _Plan(_Step.REPLACE, desired)
    return _Plan(_Step.NONE)


async def _execute(
    media: MediaServer, camera: CameraPath, plan: _Plan, result: SyncResult
) -> None:
    try:
        match plan.step:
            case _Step.REFUSE:
                result.failed += 1
                result.unfinished.add(camera.id)
                logger.warning(
                    "media path of camera %s not synced: %s", camera.code, plan.problem
                )
            case _Step.DELETE:
                await media.delete_path(camera.code)
                result.deleted += 1
                logger.info("media path of camera %s removed (disabled)", camera.code)
            case _Step.ADD:
                await media.add_path(camera.code, plan.config)
                result.added += 1
                logger.info("media path of camera %s added", camera.code)
            case _Step.REPLACE:
                await media.replace_path(camera.code, plan.config)
                result.replaced += 1
                logger.info("media path of camera %s updated", camera.code)
    except MediaServerError as error:
        result.failed += 1
        result.unfinished.add(camera.id)
        logger.warning("media path of camera %s not synced: %s", camera.code, error)
