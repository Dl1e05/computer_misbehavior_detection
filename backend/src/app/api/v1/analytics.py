"""Analytics status (SRS §9.3, §15 F1): is the ML analytics running?

A screen reads it when it opens and after a realtime "resync", to know
whether to show "analytics lost"; after that, analytics.status_changed keeps
it current. Every role that sees cameras may read it, the Administrator too.

Only what the banner and a short node list need. Not here: run_id, the
cameras and rules each node reported, ML's own clock (diagnostics for the
health endpoint later).
"""

from datetime import datetime
from typing import Annotated, Literal, get_args

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import select

from app.api.deps import SessionDep, require
from app.auth.permissions import Permission
from app.db.models import AnalyticsNode, AnalyticsState, User
from app.domain.analytics import (
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
)

router = APIRouter(prefix="/analytics", tags=["analytics"])

ViewAnalytics = Annotated[User, Depends(require(Permission.CAMERAS_VIEW))]

# Lost before any ML node has sent a heartbeat (e.g. just after a start).
# Only shown here: it is never a node's reason, so it is never stored. One
# alias for the type and the value, so the two cannot drift apart.
NoHeartbeatYet = Literal["no_heartbeat_yet"]
NO_HEARTBEAT_YET: NoHeartbeatYet = get_args(NoHeartbeatYet)[0]


class AnalyticsNodeOut(BaseModel):
    node_id: str
    status: AnalyticsNodeStatus
    lost_reason: AnalyticsLossReason | None
    # When the node last went online or lost.
    status_changed_at: datetime
    # When BE last received its heartbeat (BE's clock).
    last_seen_at: datetime
    model_version: str | None


class AnalyticsStatusOut(BaseModel):
    # available only while every known node is online. The same as the last
    # analytics.status_changed: both come from analytics_state.
    status: AnalyticsStatus
    # Why it is lost: the reason of the node lost last, or no_heartbeat_yet.
    reason: AnalyticsLossReason | NoHeartbeatYet | None
    # Since when status and reason are what they are.
    changed_at: datetime
    nodes: list[AnalyticsNodeOut]


@router.get("/status")
async def analytics_status(
    session: SessionDep, user: ViewAnalytics
) -> AnalyticsStatusOut:
    state = await session.get(AnalyticsState, 1)
    if state is None:
        raise RuntimeError("analytics_state has no row: run the migrations")
    found = list(
        await session.scalars(select(AnalyticsNode).order_by(AnalyticsNode.node_id))
    )
    return AnalyticsStatusOut(
        status=state.status,
        reason=NO_HEARTBEAT_YET
        if state.status is AnalyticsStatus.LOST and state.reason is None
        else state.reason,
        changed_at=state.changed_at,
        # Field by field: a column added to the table later must not reach
        # a response by itself.
        nodes=[
            AnalyticsNodeOut(
                node_id=node.node_id,
                status=node.status,
                lost_reason=node.lost_reason,
                status_changed_at=node.status_changed_at,
                last_seen_at=node.last_seen_at,
                model_version=node.model_version,
            )
            for node in found
        ],
    )
