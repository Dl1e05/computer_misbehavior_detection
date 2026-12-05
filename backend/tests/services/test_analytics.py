"""Applying ML heartbeats (SRS §13.3, §15 F1)."""

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode, Camera
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.camera import CameraStatus
from app.mqtt.heartbeat import parse_heartbeat
from app.services.analytics import (
    NOTHING,
    HeartbeatApplied,
    apply_heartbeat,
    mark_silent_nodes_lost,
)

MakeCamera = Callable[[str], Awaitable[Camera]]

NOW = datetime(2026, 12, 5, 9, 0, 0, tzinfo=UTC)
LATER = NOW + timedelta(seconds=5)
RUN = "ml-node-1-run-a"


def online(run_id: str = RUN, **changes: Any) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "node_id": "ml-node-1",
        "run_id": run_id,
        "status": "online",
        "sent_at": "2026-12-05T08:59:59.480Z",
        "model_version": "fight-1.3.0",
        "cameras": [],
        "dropped_stale": 2,
    } | changes


def will(run_id: str = RUN) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "node_id": "ml-node-1",
        "run_id": run_id,
        "status": "offline",
    }


def cameras(**statuses: str) -> list[dict[str, Any]]:
    return [
        {"camera_id": code.replace("_", "-"), "status": status}
        for code, status in statuses.items()
    ]


async def apply(
    session: AsyncSession, message: dict[str, Any], at: datetime = NOW
) -> HeartbeatApplied:
    heartbeat = parse_heartbeat(json.dumps(message).encode())
    return await apply_heartbeat(session, heartbeat, received_at=at)


async def node(session: AsyncSession) -> AnalyticsNode:
    session.expire_all()
    stored = await session.get(AnalyticsNode, "ml-node-1")
    assert stored is not None
    return stored


async def camera_row(session: AsyncSession, code: str) -> Camera:
    session.expire_all()
    stored = await session.scalar(select(Camera).where(Camera.code == code))
    assert stored is not None
    return stored


# The node


async def test_first_heartbeat_adds_the_node(db_session: AsyncSession) -> None:
    message = online(
        cameras=[{"camera_id": "cam-01", "status": "online", "rules": {"fight": "on"}}]
    )

    applied = await apply(db_session, message)

    assert applied.node_status is AnalyticsNodeStatus.ONLINE
    stored = await node(db_session)
    assert stored.run_id == RUN
    assert stored.status is AnalyticsNodeStatus.ONLINE
    assert stored.lost_reason is None
    assert stored.status_changed_at == NOW
    assert stored.last_seen_at == NOW
    assert stored.last_sent_at == datetime(2026, 12, 5, 8, 59, 59, 480000, tzinfo=UTC)
    assert stored.model_version == "fight-1.3.0"
    assert stored.cameras == [
        {"camera_id": "cam-01", "status": "online", "rules": {"fight": "on"}}
    ]
    assert stored.dropped_stale == 2


async def test_next_heartbeat_refreshes_but_changes_nothing(
    db_session: AsyncSession,
) -> None:
    await apply(db_session, online())

    applied = await apply(
        db_session,
        online(
            model_version="fight-1.4.0",
            dropped_stale=5,
            sent_at="2026-12-05T09:00:04.900Z",
        ),
        at=LATER,
    )

    assert applied == NOTHING
    stored = await node(db_session)
    assert stored.status_changed_at == NOW
    assert stored.last_seen_at == LATER
    assert stored.last_sent_at == datetime(2026, 12, 5, 9, 0, 4, 900000, tzinfo=UTC)
    assert stored.model_version == "fight-1.4.0"
    assert stored.dropped_stale == 5


async def test_will_of_the_current_run_marks_the_node_lost(
    db_session: AsyncSession,
) -> None:
    await apply(db_session, online())

    applied = await apply(db_session, will(), at=LATER)

    assert applied == HeartbeatApplied(node_status=AnalyticsNodeStatus.LOST)
    stored = await node(db_session)
    assert stored.status is AnalyticsNodeStatus.LOST
    assert stored.lost_reason is AnalyticsLossReason.NODE_OFFLINE
    assert stored.status_changed_at == LATER
    assert stored.last_seen_at == NOW  # the will is not a sign of life


async def test_will_of_an_old_run_is_ignored(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    # ML restarted: the new run is online; the old connection's will comes late.
    await apply(db_session, online(run_id="run-old"))
    await apply(db_session, online(run_id="run-new"), at=LATER)

    with caplog.at_level(logging.INFO, logger="app.services.analytics"):
        applied = await apply(db_session, will(run_id="run-old"), at=LATER)

    assert applied == NOTHING
    stored = await node(db_session)
    assert stored.status is AnalyticsNodeStatus.ONLINE
    assert stored.run_id == "run-new"
    assert "old Last Will ignored: node=ml-node-1" in caplog.text


async def test_will_of_an_unknown_node_is_ignored(db_session: AsyncSession) -> None:
    applied = await apply(db_session, will())

    assert applied == NOTHING
    assert await db_session.get(AnalyticsNode, "ml-node-1") is None


async def test_will_after_a_timeout_keeps_the_first_reason(
    db_session: AsyncSession,
) -> None:
    await apply(db_session, online())
    stored = await node(db_session)
    stored.status = AnalyticsNodeStatus.LOST
    stored.lost_reason = AnalyticsLossReason.HEARTBEAT_TIMEOUT
    stored.status_changed_at = LATER
    await db_session.flush()

    applied = await apply(db_session, will(), at=LATER + timedelta(seconds=5))

    assert applied == NOTHING
    stored = await node(db_session)
    assert stored.lost_reason is AnalyticsLossReason.HEARTBEAT_TIMEOUT
    assert stored.status_changed_at == LATER


@pytest.mark.parametrize("run_id", [RUN, "run-after-restart"])
async def test_heartbeat_brings_a_lost_node_back(
    db_session: AsyncSession, run_id: str
) -> None:
    await apply(db_session, online())
    await apply(db_session, will(), at=LATER)
    back = LATER + timedelta(seconds=7)

    applied = await apply(db_session, online(run_id=run_id), at=back)

    assert applied.node_status is AnalyticsNodeStatus.ONLINE
    stored = await node(db_session)
    assert stored.status is AnalyticsNodeStatus.ONLINE
    assert stored.lost_reason is None
    assert stored.status_changed_at == back
    assert stored.run_id == run_id


# Cameras


async def test_cameras_get_the_status_ml_reports(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    up = await make_camera("cam-01")
    down = await make_camera("cam-02")
    down.status = CameraStatus.ONLINE
    down.last_seen_at = NOW - timedelta(minutes=1)
    await db_session.flush()

    applied = await apply(
        db_session, online(cameras=cameras(cam_01="online", cam_02="offline"))
    )

    assert applied.cameras == {
        "cam-01": CameraStatus.ONLINE,
        "cam-02": CameraStatus.OFFLINE,
    }
    up = await camera_row(db_session, "cam-01")
    assert (up.status, up.last_seen_at) == (CameraStatus.ONLINE, NOW)
    down = await camera_row(db_session, "cam-02")
    # last_seen_at is when the stream was last seen: it stays.
    assert (down.status, down.last_seen_at) == (
        CameraStatus.OFFLINE,
        NOW - timedelta(minutes=1),
    )


async def test_only_changed_cameras_are_reported(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await make_camera("cam-02")
    await apply(db_session, online(cameras=cameras(cam_01="online", cam_02="offline")))

    applied = await apply(
        db_session,
        online(cameras=cameras(cam_01="online", cam_02="offline")),
        at=LATER,
    )

    assert applied == NOTHING
    # Still seen: an online camera's last_seen_at moves on.
    assert (await camera_row(db_session, "cam-01")).last_seen_at == LATER


async def test_a_camera_that_failed_and_came_back(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))
    await apply(db_session, online(cameras=cameras(cam_01="offline")), at=LATER)
    back = LATER + timedelta(seconds=5)

    applied = await apply(db_session, online(cameras=cameras(cam_01="online")), at=back)

    assert applied.cameras == {"cam-01": CameraStatus.ONLINE}
    stored = await camera_row(db_session, "cam-01")
    assert (stored.status, stored.last_seen_at) == (CameraStatus.ONLINE, back)


async def test_an_error_camera_reported_offline_becomes_offline(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-01")
    camera.status = CameraStatus.ERROR
    await db_session.flush()

    applied = await apply(db_session, online(cameras=cameras(cam_01="offline")))

    assert applied.cameras == {"cam-01": CameraStatus.OFFLINE}


async def test_status_is_not_an_edit_of_the_camera(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # An Administrator editing the camera sends the version they read; a
    # heartbeat every 5 s must not make that a 409.
    camera = await make_camera("cam-01")
    version, updated_at = camera.version, camera.updated_at

    await apply(db_session, online(cameras=cameras(cam_01="online")))
    await apply(db_session, online(cameras=cameras(cam_01="offline")), at=LATER)

    stored = await camera_row(db_session, "cam-01")
    assert stored.status is CameraStatus.OFFLINE
    assert (stored.version, stored.updated_at) == (version, updated_at)


async def test_cameras_not_reported_keep_their_status(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    camera = await make_camera("cam-02")
    camera.status = CameraStatus.ONLINE
    await db_session.flush()

    await apply(db_session, online(cameras=cameras(cam_01="offline")))

    assert (await camera_row(db_session, "cam-02")).status is CameraStatus.ONLINE


@pytest.mark.parametrize(
    "now_reported",
    [
        pytest.param(cameras(cam_02="online"), id="list-changed"),
        pytest.param([], id="list-empty"),
    ],
)
async def test_a_camera_no_longer_listed_goes_offline(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    now_reported: list[dict[str, Any]],
) -> None:
    # Disabled, or moved to another node: nobody watches its stream now.
    await make_camera("cam-01")
    await make_camera("cam-02")
    await apply(db_session, online(cameras=cameras(cam_01="online", cam_02="online")))

    applied = await apply(db_session, online(cameras=now_reported), at=LATER)

    assert applied.cameras["cam-01"] is CameraStatus.OFFLINE
    stored = await camera_row(db_session, "cam-01")
    # Last seen when it was last listed online.
    assert (stored.status, stored.last_seen_at) == (CameraStatus.OFFLINE, NOW)


async def test_a_dropped_camera_already_offline_is_no_change(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="offline")))

    applied = await apply(db_session, online(cameras=[]), at=LATER)

    assert applied == NOTHING


async def test_a_camera_listed_again_comes_back(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))
    await apply(db_session, online(cameras=[]), at=LATER)
    back = LATER + timedelta(seconds=5)

    applied = await apply(db_session, online(cameras=cameras(cam_01="online")), at=back)

    assert applied.cameras == {"cam-01": CameraStatus.ONLINE}


async def test_cameras_keep_their_status_when_the_node_is_lost(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # Nobody knows their state then; "analytics lost" is shown on its own.
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))

    applied = await apply(db_session, will(), at=LATER)

    assert applied.cameras == {}
    stored = await camera_row(db_session, "cam-01")
    assert (stored.status, stored.last_seen_at) == (CameraStatus.ONLINE, NOW)


async def test_unknown_cameras_are_skipped_and_logged_once(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    caplog: pytest.LogCaptureFixture,
) -> None:
    await make_camera("cam-01")
    reported = cameras(cam_01="online", cam_09="online", cam_08="offline")

    with caplog.at_level(logging.WARNING, logger="app.services.analytics"):
        applied = await apply(db_session, online(cameras=reported))
        await apply(db_session, online(cameras=reported), at=LATER)

    assert applied.cameras == {"cam-01": CameraStatus.ONLINE}
    assert (
        await db_session.scalar(select(Camera.code).where(Camera.code == "cam-09"))
        is None
    )
    warnings = [r.getMessage() for r in caplog.records]
    assert warnings == [
        "heartbeat names unknown cameras: node=ml-node-1 cameras=cam-08,cam-09"
    ]


async def test_unknown_cameras_are_logged_again_when_the_list_changes(
    db_session: AsyncSession, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="app.services.analytics"):
        await apply(db_session, online(cameras=cameras(cam_09="online")))
        await apply(
            db_session,
            online(cameras=cameras(cam_09="online", cam_07="online")),
            at=LATER,
        )

    assert len(caplog.records) == 2


# Silent nodes (the timers worker)

SILENCE = timedelta(seconds=15)


async def add_node(
    session: AsyncSession, node_id: str, seen: datetime, status: str = "online"
) -> None:
    message = online() | {"node_id": node_id}
    await apply(session, message, at=seen)
    if status == "offline":
        await apply(session, will() | {"node_id": node_id}, at=seen)


async def silent_lost(session: AsyncSession, now: datetime) -> list[str]:
    return await mark_silent_nodes_lost(session, now=now, silence=SILENCE)


async def test_a_silent_node_is_lost(db_session: AsyncSession) -> None:
    await add_node(db_session, "ml-node-1", NOW)
    check = NOW + SILENCE + timedelta(milliseconds=1)

    assert await silent_lost(db_session, check) == ["ml-node-1"]

    stored = await node(db_session)
    assert stored.status is AnalyticsNodeStatus.LOST
    assert stored.lost_reason is AnalyticsLossReason.HEARTBEAT_TIMEOUT
    assert stored.status_changed_at == check
    # What the node last said stays, for diagnostics.
    assert stored.last_seen_at == NOW
    assert stored.model_version == "fight-1.3.0"


async def test_a_node_within_the_silence_stays_online(
    db_session: AsyncSession,
) -> None:
    await add_node(db_session, "ml-node-1", NOW)

    # Exactly the limit is not yet longer than it.
    assert await silent_lost(db_session, NOW + SILENCE) == []
    assert (await node(db_session)).status is AnalyticsNodeStatus.ONLINE


async def test_only_silent_online_nodes_are_marked(db_session: AsyncSession) -> None:
    old = NOW - timedelta(minutes=5)
    await add_node(db_session, "node-c", old)
    await add_node(db_session, "node-a", old)
    await add_node(db_session, "node-fresh", NOW)
    await add_node(db_session, "node-gone", old, status="offline")

    assert await silent_lost(db_session, NOW + timedelta(seconds=1)) == [
        "node-a",
        "node-c",
    ]

    db_session.expire_all()
    gone = await db_session.get(AnalyticsNode, "node-gone")
    assert gone is not None
    # Already lost: its reason and time stay.
    assert gone.lost_reason is AnalyticsLossReason.NODE_OFFLINE
    assert gone.status_changed_at == old
    fresh = await db_session.get(AnalyticsNode, "node-fresh")
    assert fresh is not None
    assert fresh.status is AnalyticsNodeStatus.ONLINE


async def test_a_lost_node_is_not_marked_again(db_session: AsyncSession) -> None:
    await add_node(db_session, "ml-node-1", NOW)
    first = NOW + timedelta(seconds=16)
    await silent_lost(db_session, first)

    assert await silent_lost(db_session, first + timedelta(seconds=1)) == []
    assert (await node(db_session)).status_changed_at == first


async def test_silence_keeps_the_cameras_status(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))

    await silent_lost(db_session, NOW + timedelta(minutes=1))

    stored = await camera_row(db_session, "cam-01")
    assert (stored.status, stored.last_seen_at) == (CameraStatus.ONLINE, NOW)
