"""Analytics status (SRS §9.3, §15 F1): is the ML analytics running?

A screen reads it when it opens and after a realtime "resync", to know
whether to show "analytics lost"; after that, analytics.status_changed keeps
it current. Every role that sees cameras may read it, the Administrator too.

Only what the banner and a short node list need. Not here: run_id, the
cameras and rules each node reported, ML's own clock (in /diagnostics, for
the Administrator).

The Administrator may remove a retired node that is lost; otherwise it
would keep analytics lost for good (DELETE /analytics/nodes/{node_id}).
"""

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel
from sqlalchemy import select

from app.api.changes import actor_of, refuse
from app.api.deps import SessionDep, require
from app.auth.permissions import Permission
from app.db.models import AnalyticsNode, AnalyticsState, User
from app.domain.analytics import (
    NO_HEARTBEAT_YET,
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
    NoHeartbeatYet,
    node_id_valid,
)
from app.domain.audit import AuditObjectType
from app.services.analytics import REMOVE_NODE, remove_node
from app.services.changes import ChangeFailed

router = APIRouter(prefix="/analytics", tags=["analytics"])

ViewAnalytics = Annotated[User, Depends(require(Permission.CAMERAS_VIEW))]
ManageNodes = Annotated[User, Depends(require(Permission.ML_NODES_MANAGE))]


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


@router.delete("/nodes/{node_id}", status_code=204)
async def delete_node(
    node_id: str, request: Request, session: SessionDep, user: ManageNodes
) -> Response:
    """Removes a retired ML node that is lost (Administrator, audited)."""
    actor = actor_of(user, request)
    try:
        # A node_id that is not valid finds no node either: 404.
        await remove_node(session, node_id, actor=actor, now=datetime.now(UTC))
    except ChangeFailed as failure:
        raise await refuse(
            session,
            failure,
            action=REMOVE_NODE,
            object_type=AuditObjectType.ML_NODE,
            # A path is untrusted: only a valid node id is stored.
            object_id=node_id if node_id_valid(node_id) else None,
            actor=actor,
        ) from None
    await session.commit()
    return Response(status_code=204)
