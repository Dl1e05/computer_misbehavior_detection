from datetime import datetime

from sqlalchemy import CheckConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.domain.worker import WorkerName


class WorkerStatus(Base):
    """One worker's last report about itself (SRS §8.10, §18.6, BE-FR-09).

    Each worker writes its row every few seconds; the health endpoint reads
    them. A row whose reported_at is old means the worker is down, whatever
    the other columns say. Times are BE's clock.
    """

    __tablename__ = "worker_status"
    __table_args__ = (
        # Only the events worker talks to the broker.
        CheckConstraint(
            "(worker = 'events') = (broker_connected IS NOT NULL)",
            name="broker_only_for_events",
        ),
        CheckConstraint(
            "worker = 'events' OR last_event_at IS NULL",
            name="last_event_only_for_events",
        ),
        # Only the archive worker talks to the media server and the storage,
        # and it checks both in every report.
        CheckConstraint(
            "(worker = 'archive') = (media_server_reachable IS NOT NULL)",
            name="media_server_only_for_archive",
        ),
        CheckConstraint(
            "(worker = 'archive') = (clip_storage_reachable IS NOT NULL)",
            name="clip_storage_only_for_archive",
        ),
        CheckConstraint(
            "worker = 'timers' OR face_db_available IS NULL",
            name="face_db_only_for_timers",
        ),
    )

    worker: Mapped[WorkerName] = mapped_column(primary_key=True)
    # When the running process started: a recent time after a crash shows
    # the restart.
    started_at: Mapped[datetime]
    # When this row was last written: the worker's proof of life.
    reported_at: Mapped[datetime]
    # Events worker: connected to the broker and subscribed.
    broker_connected: Mapped[bool | None]
    # Events worker: when the last ML event arrived (saved or not). Nothing
    # for heartbeats: analytics_nodes has those.
    last_event_at: Mapped[datetime | None]
    # Archive worker: the media server and the clip storage answered with
    # our login.
    media_server_reachable: Mapped[bool | None]
    clip_storage_reachable: Mapped[bool | None]
    # Timers worker: whether its last face search reached the Face DB; None
    # before the first one (SRS §11.7).
    face_db_available: Mapped[bool | None]
