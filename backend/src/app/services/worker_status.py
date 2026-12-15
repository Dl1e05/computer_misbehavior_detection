"""Workers reporting on themselves for the health check (SRS §18.6).

Written by each worker every few seconds, never by the API. One upsert per
report: the first report of a worker creates its row.
"""

from datetime import datetime

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import WorkerStatus
from app.domain.worker import WorkerName

# How often a worker writes its row. The health check calls a worker down
# when its row is several of these old.
REPORT_EVERY = 5.0  # seconds


async def save_worker_status(
    session: AsyncSession,
    worker: WorkerName,
    *,
    started_at: datetime,
    now: datetime,
    broker_connected: bool | None = None,
    last_event_at: datetime | None = None,
    media_server_reachable: bool | None = None,
    clip_storage_reachable: bool | None = None,
    face_db_available: bool | None = None,
) -> None:
    """Writes the worker's row; the caller commits.

    last_event_at None keeps the stored one: after a restart the last event
    is still the one before it, until a new one arrives.
    """
    statement = insert(WorkerStatus).values(
        worker=worker,
        started_at=started_at,
        reported_at=now,
        broker_connected=broker_connected,
        last_event_at=last_event_at,
        media_server_reachable=media_server_reachable,
        clip_storage_reachable=clip_storage_reachable,
        face_db_available=face_db_available,
    )
    new = statement.excluded
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[WorkerStatus.worker],
            set_={
                "started_at": new.started_at,
                "reported_at": new.reported_at,
                "broker_connected": new.broker_connected,
                "media_server_reachable": new.media_server_reachable,
                "clip_storage_reachable": new.clip_storage_reachable,
                "face_db_available": new.face_db_available,
                "last_event_at": func.coalesce(
                    new.last_event_at, WorkerStatus.last_event_at
                ),
            },
        )
    )
