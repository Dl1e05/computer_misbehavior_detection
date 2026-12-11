from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base, TimestampMixin
from app.domain.analytics import (
    NODE_ID_PATTERN,
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
)

# The same pattern for the CHECK, without the backslash: a "-" last in the
# brackets is a plain dash in every regex flavour, so nothing depends on how
# Postgres reads "\-".
_ID_FORMAT = NODE_ID_PATTERN.replace(r"\-", "-")


class AnalyticsNode(TimestampMixin, Base):
    """One ML node as its heartbeats show it (SRS §15 F1).

    Written by the events worker (heartbeats) and the timers worker
    (timeouts); the Administrator may only remove a lost one. No version
    column: nobody edits it, and a version stepping every 5 s would only
    mean work.
    """

    __tablename__ = "analytics_nodes"
    __table_args__ = (
        CheckConstraint(f"node_id ~ '{_ID_FORMAT}'", name="node_id_format"),
        CheckConstraint(f"run_id ~ '{_ID_FORMAT}'", name="run_id_format"),
        # A lost node always says why; an online one never has a reason.
        CheckConstraint(
            "(status = 'online') = (lost_reason IS NULL)",
            name="lost_reason_only_when_lost",
        ),
        CheckConstraint("jsonb_typeof(cameras) = 'array'", name="cameras_is_array"),
        CheckConstraint("dropped_stale >= 0", name="dropped_stale_not_negative"),
    )

    # ML's own node name, e.g. "ml-node-1"; it is in the heartbeat topic.
    node_id: Mapped[str] = mapped_column(primary_key=True)
    # Changes on every ML start. A Last Will from an older run is ignored.
    run_id: Mapped[str]
    status: Mapped[AnalyticsNodeStatus]
    lost_reason: Mapped[AnalyticsLossReason | None]
    # When status last changed: the time in analytics.status_changed.
    status_changed_at: Mapped[datetime]
    # OUR receive time of the last online heartbeat. The timeout uses it,
    # never sent_at: ML's clock may be off.
    last_seen_at: Mapped[datetime]
    # ML's sent_at of that heartbeat, kept to see clock skew (diagnostics).
    last_sent_at: Mapped[datetime | None]
    model_version: Mapped[str | None]
    # The last heartbeat's per-camera list as ML sent it:
    # [{"camera_id": "cam-01", "status": "online", "rules": {"fight": "on"}}]
    cameras: Mapped[list[dict[str, Any]]] = mapped_column(
        JSONB, server_default=text("'[]'::jsonb")
    )
    # Events ML dropped as too old since it started (heartbeat.schema.json).
    dropped_stale: Mapped[int | None]


class AnalyticsState(Base):
    """Analytics as last announced to the screens: exactly one row (id 1).

    Every change of a node's status compares the nodes with this row, under
    its lock, and announces analytics.status_changed when the status or the
    reason differs. So nothing is announced twice or missed, whichever
    writer changed the nodes, and GET /analytics/status shows the same.
    Created by its migration; the app may only read and update it.
    """

    __tablename__ = "analytics_state"
    __table_args__ = (
        CheckConstraint("id = 1", name="single_row"),
        CheckConstraint(
            "status = 'lost' OR reason IS NULL", name="reason_only_when_lost"
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    status: Mapped[AnalyticsStatus]
    # None while lost: no node has sent a heartbeat yet.
    reason: Mapped[AnalyticsLossReason | None]
    changed_at: Mapped[datetime]
