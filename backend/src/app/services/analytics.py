"""Applying ML heartbeats: node state and camera status (SRS §13.3, §15 F1).

Until there is a media server contract, the cameras' status comes from what
the ML node reports for each camera: whether its stream is coming in.

Every change is announced in the same transaction (§9.3): a camera whose
status changed, and analytics as a whole when it flips between available
and lost. Only changes are announced, never each heartbeat.

Nothing here commits; the caller does.
"""

import logging
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import Update, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, AnalyticsState, Camera
from app.domain.analytics import (
    NO_HEARTBEAT_YET,
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
)
from app.domain.audit import AuditObjectType
from app.domain.camera import CameraStatus
from app.mqtt.heartbeat import Heartbeat, ReportedStatus
from app.services.changes import Actor, ChangeFailed, not_found, success_entry
from app.services.realtime import announce_analytics_status, announce_camera_status

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeartbeatApplied:
    """What a heartbeat changed; only changes are announced (task 15b)."""

    # The node's new status, if it changed or the node is new.
    node_status: AnalyticsNodeStatus | None = None
    # Cameras whose status changed, by code.
    cameras: Mapping[str, CameraStatus] = field(default_factory=dict)


NOTHING = HeartbeatApplied()


@dataclass(frozen=True)
class NodeState:
    status: AnalyticsNodeStatus
    lost_reason: AnalyticsLossReason | None
    status_changed_at: datetime


def overall(
    nodes: Iterable[NodeState],
) -> tuple[AnalyticsStatus, AnalyticsLossReason | None]:
    """Analytics as the screens show it.

    Available only while every known node is online. Lost if any node is
    lost, with the reason of the one lost last; also lost, with no reason,
    when no node has ever been seen.
    """
    nodes = list(nodes)
    lost = [node for node in nodes if node.status is AnalyticsNodeStatus.LOST]
    if not nodes:
        return AnalyticsStatus.LOST, None
    if not lost:
        return AnalyticsStatus.AVAILABLE, None
    latest = max(lost, key=lambda node: node.status_changed_at)
    return AnalyticsStatus.LOST, latest.lost_reason


async def apply_heartbeat(
    session: AsyncSession, heartbeat: Heartbeat, *, received_at: datetime
) -> HeartbeatApplied:
    """Saves one heartbeat; received_at is OUR clock, never ML's sent_at."""
    node = await session.scalar(
        select(AnalyticsNode)
        .where(AnalyticsNode.node_id == heartbeat.node_id)
        # The timers worker marks nodes lost at the same time; locked, the
        # two cannot overwrite each other.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if heartbeat.status is ReportedStatus.OFFLINE:
        applied = _went_offline(node, heartbeat, received_at)
    else:
        applied = await _online(session, node, heartbeat, received_at)
    await session.flush()
    if applied.node_status is not None:
        await sync_analytics(session, now=received_at)
    return applied


def _went_offline(
    node: AnalyticsNode | None, heartbeat: Heartbeat, received_at: datetime
) -> HeartbeatApplied:
    """The Last Will: the node's connection to the broker ended."""
    if node is None:
        return NOTHING  # a node never seen online has nothing to lose
    if node.run_id != heartbeat.run_id:
        # The will of an earlier run, delivered late: the current run lives.
        logger.info("old Last Will ignored: node=%s", node.node_id)
        return NOTHING
    if node.status is AnalyticsNodeStatus.LOST:
        return NOTHING  # already lost by timeout; that reason stays
    node.status = AnalyticsNodeStatus.LOST
    node.lost_reason = AnalyticsLossReason.NODE_OFFLINE
    node.status_changed_at = received_at
    # The cameras keep their last status: with the node gone nobody knows
    # it, and "analytics lost" is shown on its own.
    return HeartbeatApplied(node_status=AnalyticsNodeStatus.LOST)


async def _online(
    session: AsyncSession,
    node: AnalyticsNode | None,
    heartbeat: Heartbeat,
    received_at: datetime,
) -> HeartbeatApplied:
    reported_before = (
        {camera["camera_id"] for camera in node.cameras} if node else set()
    )
    node_status = None
    if node is None:
        node = AnalyticsNode(
            node_id=heartbeat.node_id,
            status=AnalyticsNodeStatus.ONLINE,
            status_changed_at=received_at,
        )
        session.add(node)
        node_status = AnalyticsNodeStatus.ONLINE
    elif node.status is not AnalyticsNodeStatus.ONLINE:
        node.status = AnalyticsNodeStatus.ONLINE
        node.lost_reason = None
        node.status_changed_at = received_at
        node_status = AnalyticsNodeStatus.ONLINE
    # A new run_id is a restarted node: from now on only its will counts.
    node.run_id = heartbeat.run_id
    node.last_seen_at = received_at
    node.last_sent_at = heartbeat.sent_at
    node.model_version = heartbeat.model_version
    node.cameras = [camera.model_dump(mode="json") for camera in heartbeat.cameras]
    node.dropped_stale = heartbeat.dropped_stale

    cameras = await _set_camera_status(session, heartbeat, reported_before, received_at)
    return HeartbeatApplied(node_status=node_status, cameras=cameras)


async def _set_camera_status(
    session: AsyncSession,
    heartbeat: Heartbeat,
    reported_before: Collection[str],
    received_at: datetime,
) -> dict[str, CameraStatus]:
    reported = {camera.camera_id: camera.status for camera in heartbeat.cameras}
    if set(reported) != set(reported_before):
        # Checked when the node's list changes, not every 5 s.
        await _log_unknown(session, heartbeat.node_id, reported)

    # Unknown codes need no filter: an UPDATE of them changes no row.
    online = sorted(
        code for code, status in reported.items() if status is ReportedStatus.ONLINE
    )
    # No longer listed (disabled, or moved to another node): nobody watches
    # its stream now, unless another node already reports it online.
    dropped = set(reported_before) - set(reported)
    if dropped:
        dropped -= await _online_elsewhere(session, heartbeat.node_id, dropped)
    offline = sorted(
        {code for code, status in reported.items() if status is ReportedStatus.OFFLINE}
        | dropped
    )
    changed: dict[str, CameraStatus] = {}
    if online:
        await session.execute(_camera_update(online).values(last_seen_at=received_at))
        changed |= await _change_status(
            session, online, CameraStatus.ONLINE, received_at
        )
    if offline:
        changed |= await _change_status(
            session, offline, CameraStatus.OFFLINE, received_at
        )
    return changed


async def _online_elsewhere(
    session: AsyncSession, node_id: str, codes: Collection[str]
) -> set[str]:
    """The cameras among codes that another online node reports online.

    A camera moved to another node is not announced offline by the node it
    left (then online again 5 s later). Which node owns a camera that two
    list at once is an open question for ML.
    """
    lists = await session.scalars(
        select(AnalyticsNode.cameras).where(
            AnalyticsNode.node_id != node_id,
            AnalyticsNode.status == AnalyticsNodeStatus.ONLINE,
        )
    )
    return {
        camera["camera_id"]
        for cameras in lists
        for camera in cameras
        if camera.get("status") == ReportedStatus.ONLINE.value
        and camera.get("camera_id") in codes
    }


async def _log_unknown(
    session: AsyncSession, node_id: str, reported: Collection[str]
) -> None:
    if not reported:
        return
    known = set(
        await session.scalars(select(Camera.code).where(Camera.code.in_(reported)))
    )
    unknown = sorted(set(reported) - known)
    if unknown:
        # The codes passed the ID format check, so they are safe to log.
        logger.warning(
            "heartbeat names unknown cameras: node=%s cameras=%s",
            node_id,
            ",".join(unknown),
        )


def _camera_update(codes: list[str]) -> Update:
    # A plain UPDATE, not a change to a loaded Camera: the ORM would step the
    # version, and an Administrator's edit (expected_version) would fail
    # with 409 every 5 s. updated_at stays too: status is not an edit.
    return (
        update(Camera)
        .where(Camera.code.in_(codes))
        .values(updated_at=Camera.updated_at)
        .execution_options(synchronize_session=False)
    )


async def _change_status(
    session: AsyncSession,
    codes: list[str],
    status: CameraStatus,
    changed_at: datetime,
) -> dict[str, CameraStatus]:
    """Sets the status where it differs, and announces each camera changed."""
    result = await session.execute(
        _camera_update(codes)
        .where(Camera.status != status)
        .values(status=status)
        .returning(Camera.id, Camera.code, Camera.last_seen_at)
    )
    changed: dict[str, CameraStatus] = {}
    for camera_id, code, last_seen_at in sorted(result.all(), key=lambda row: row[1]):
        await announce_camera_status(
            session,
            camera_id=camera_id,
            status=status,
            last_seen_at=last_seen_at,
            changed_at=changed_at,
        )
        changed[code] = status
    return changed


async def sync_analytics(session: AsyncSession, *, now: datetime) -> None:
    """Announces analytics if the nodes now differ from what was announced.

    Called after any change of a node's status, once it is flushed. Compares
    status and reason: a new reason while still lost is announced too, so
    the screens always show what GET /analytics/status shows.
    """
    # The row's lock orders every such change: the next one waits here for
    # this one to commit, then compares against its result. So two nodes
    # changing at once can neither both announce nor both miss a change.
    state = await session.scalar(
        select(AnalyticsState)
        .where(AnalyticsState.id == 1)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if state is None:
        raise RuntimeError("analytics_state has no row: run the migrations")
    # Read after the lock: a new statement, so it sees the changes the
    # transaction before this one committed.
    rows = await session.execute(
        select(
            AnalyticsNode.status,
            AnalyticsNode.lost_reason,
            AnalyticsNode.status_changed_at,
        )
    )
    status, reason = overall(NodeState(*row) for row in rows)
    if (status, reason) == (state.status, state.reason):
        return
    state.status, state.reason, state.changed_at = status, reason, now
    await session.flush()
    await announce_analytics_status(
        session,
        status=status,
        # Lost without a node's reason: there is no node at all (stored as
        # NULL, shown as no_heartbeat_yet, like GET /analytics/status).
        reason=NO_HEARTBEAT_YET
        if status is AnalyticsStatus.LOST and reason is None
        else reason,
        changed_at=now,
    )


async def mark_silent_nodes_lost(
    session: AsyncSession, *, now: datetime, silence: timedelta
) -> list[str]:
    """Marks online nodes without a heartbeat for longer than silence as lost.

    Returns their node_ids. The caller commits. now is the timers worker's
    clock and last_seen_at the events worker's: two processes, compared
    as one clock because both run on the same host (compose).
    """
    result = await session.execute(
        update(AnalyticsNode)
        # One statement: a heartbeat saving at this moment holds the row's
        # lock, and Postgres checks this WHERE again on the row it saved,
        # so a node that has just spoken is not marked lost.
        .where(
            AnalyticsNode.status == AnalyticsNodeStatus.ONLINE,
            AnalyticsNode.last_seen_at < now - silence,
        )
        .values(
            status=AnalyticsNodeStatus.LOST,
            lost_reason=AnalyticsLossReason.HEARTBEAT_TIMEOUT,
            status_changed_at=now,
        )
        .returning(AnalyticsNode.node_id)
        .execution_options(synchronize_session=False)
    )
    # Cameras keep their last status, as for the Last Will.
    lost = sorted(result.scalars())
    if lost:
        await sync_analytics(session, now=now)
    return lost


REMOVE_NODE = "ml_node.remove"


async def remove_node(
    session: AsyncSession, node_id: str, *, actor: Actor, now: datetime
) -> None:
    """Forgets a retired ML node, or raises ChangeFailed. The caller commits.

    Without this, a node taken out of service stays lost, and so analytics
    stays lost for good. Only a lost node: an online one would only come
    back with its next heartbeat. One that does come back later is simply
    new again.
    """
    node = await session.scalar(
        select(AnalyticsNode)
        .where(AnalyticsNode.node_id == node_id)
        # The same lock as a heartbeat's: one arriving now waits, then finds
        # no node and starts a new one.
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if node is None:
        raise not_found("ML node")
    if node.status is AnalyticsNodeStatus.ONLINE:
        raise ChangeFailed(
            409, "NODE_ONLINE", "The ML node is online; only a lost one can be removed."
        )
    codes = {camera["camera_id"] for camera in node.cameras}
    await session.delete(node)
    await session.flush()
    # Its cameras, like cameras dropped from its list: nobody watches their
    # streams now, unless another node reports them online.
    offline = sorted(codes - await _online_elsewhere(session, node_id, codes))
    await _change_status(session, offline, CameraStatus.OFFLINE, now)
    await sync_analytics(session, now=now)
    session.add(success_entry(REMOVE_NODE, AuditObjectType.ML_NODE, node_id, actor))
