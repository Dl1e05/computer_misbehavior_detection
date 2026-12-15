"""Health (SRS §8.10, §18.6): anonymous, for probes and the deployment check.

Only states, never details: no hostnames, versions, times or errors. The
details are in /diagnostics, for logged-in HOS and ADM.
"""

from datetime import UTC, datetime
from typing import Literal

from fastapi import APIRouter, Response
from pydantic import BaseModel

from app.api.deps import SessionDep
from app.services.health import ComponentStatus, Overall, check_readiness

router = APIRouter(prefix="/health", tags=["health"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class Components(BaseModel):
    # ok, unreachable or wrong_schema. Only this decides "ready".
    database: ComponentStatus
    # The background workers: ok or down (unknown without a database).
    events_worker: ComponentStatus
    timers_worker: ComponentStatus
    archive_worker: ComponentStatus
    # ok or disconnected; unknown while the events worker is down.
    broker: ComponentStatus
    # ML heartbeats: ok or lost.
    analytics: ComponentStatus
    # ok or unreachable, as the worker that uses each one sees it;
    # unknown while that worker is down. Clip storage and media server: the
    # archive worker; Face DB: the timers worker's searches.
    media_server: ComponentStatus
    clip_storage: ComponentStatus
    face_db: ComponentStatus


class ReadinessResponse(BaseModel):
    # ok: everything works. degraded: the API works, something else does
    # not (see components). down: not ready, the API cannot work.
    status: Overall
    ready: bool
    components: Components


@router.get("/live")
async def health_live() -> HealthResponse:
    return HealthResponse()


@router.get(
    "/ready",
    responses={503: {"model": ReadinessResponse, "description": "Not ready"}},
)
async def health_ready(session: SessionDep, response: Response) -> ReadinessResponse:
    readiness = await check_readiness(session, now=datetime.now(UTC))
    if not readiness.ready:
        # The same body: a probe looks at the code, a person at the parts.
        response.status_code = 503
    return ReadinessResponse(
        status=readiness.overall,
        ready=readiness.ready,
        components=Components(
            database=readiness.database,
            events_worker=readiness.events_worker,
            timers_worker=readiness.timers_worker,
            archive_worker=readiness.archive_worker,
            broker=readiness.broker,
            analytics=readiness.analytics,
            media_server=readiness.media_server,
            clip_storage=readiness.clip_storage,
            face_db=readiness.face_db,
        ),
    )
