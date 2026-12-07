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

from sqlalchemy import Update, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, Camera
from app.domain.analytics import (
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
)
from app.domain.camera import CameraStatus
from app.mqtt.heartbeat import Heartbeat, ReportedStatus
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

# Key of the transaction lock every node status change takes before it
# compares analytics before and after (any fixed number, unique in the app).
_STATUS_LOCK = 0x5A_4E_0D_E5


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
    before = node.status if node else None
    if heartbeat.status is ReportedStatus.OFFLINE:
        applied = _went_offline(node, heartbeat, received_at)
    else:
        applied = await _online(session, node, heartbeat, received_at)
    await session.flush()
    if applied.node_status is not None:
        await _announce_if_flipped(
            session, {heartbeat.node_id: before}, now=received_at
        )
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
    offline = sorted(
        {code for code, status in reported.items() if status is ReportedStatus.OFFLINE}
        # No longer listed (disabled, or moved to another node): nobody
        # watches its stream now.
        | (set(reported_before) - set(reported))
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


async def _announce_if_flipped(
    session: AsyncSession,
    previous: Mapping[str, AnalyticsNodeStatus | None],
    *,
    now: datetime,
) -> None:
    """Announces analytics if these nodes' changes flipped it as a whole.

    previous: each changed node's status before this transaction, None for a
    node seen for the first time. Called after the changes are flushed.
    """
    # Every status change waits here for the one before it to commit, so
    # each compares against the last one's result: two nodes changing at
    # once can neither both miss the flip nor both announce it.
    await session.execute(select(func.pg_advisory_xact_lock(_STATUS_LOCK)))
    rows = (
        await session.execute(
            select(
                AnalyticsNode.node_id,
                AnalyticsNode.status,
                AnalyticsNode.lost_reason,
                AnalyticsNode.status_changed_at,
            )
        )
    ).all()
    after: list[NodeState] = []
    before: list[NodeState] = []
    for node_id, node_status, lost_reason, changed_at in rows:
        after.append(NodeState(node_status, lost_reason, changed_at))
        if node_id not in previous:
            before.append(after[-1])
        elif (old := previous[node_id]) is not None:
            # Only the status counts for "before"; its reason is not shown.
            before.append(NodeState(old, None, changed_at))
    was, _ = overall(before)
    status, reason = overall(after)
    if status is not was:
        await announce_analytics_status(
            session, status=status, reason=reason, changed_at=now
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
        await _announce_if_flipped(
            session, dict.fromkeys(lost, AnalyticsNodeStatus.ONLINE), now=now
        )
    return lost
