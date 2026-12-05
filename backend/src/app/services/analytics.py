"""Applying ML heartbeats: node state and camera status (SRS §13.3, §15 F1).

Until there is a media server contract, the cameras' status comes from what
the ML node reports for each camera: whether its stream is coming in.

Nothing here commits; the caller does.
"""

import logging
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from sqlalchemy import Update, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, Camera
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.camera import CameraStatus
from app.mqtt.heartbeat import Heartbeat, ReportedStatus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HeartbeatApplied:
    """What a heartbeat changed; only changes are announced (task 15b)."""

    # The node's new status, if it changed or the node is new.
    node_status: AnalyticsNodeStatus | None = None
    # Cameras whose status changed, by code.
    cameras: Mapping[str, CameraStatus] = field(default_factory=dict)


NOTHING = HeartbeatApplied()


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
        changed |= await _change_status(session, online, CameraStatus.ONLINE)
    if offline:
        changed |= await _change_status(session, offline, CameraStatus.OFFLINE)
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
    session: AsyncSession, codes: list[str], status: CameraStatus
) -> dict[str, CameraStatus]:
    result = await session.execute(
        _camera_update(codes)
        .where(Camera.status != status)
        .values(status=status)
        .returning(Camera.code)
    )
    return dict.fromkeys(result.scalars(), status)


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
    return sorted(result.scalars())
