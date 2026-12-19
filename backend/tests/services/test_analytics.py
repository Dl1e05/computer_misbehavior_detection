"""Applying ML heartbeats (SRS §13.3, §15 F1)."""

import json
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import (
    AnalyticsNode,
    AnalyticsState,
    AuditEntry,
    Camera,
    Notification,
    User,
)
from app.domain.analytics import (
    NO_HEARTBEAT_YET,
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    AnalyticsStatus,
    NoHeartbeatYet,
)
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.camera import CameraStatus
from app.domain.incident import Role
from app.domain.notification import NotificationKind
from app.mqtt.heartbeat import parse_heartbeat
from app.services import analytics as analytics_service
from app.services.analytics import (
    NOTHING,
    HeartbeatApplied,
    NodeState,
    apply_heartbeat,
    mark_silent_nodes_lost,
    overall,
    remove_node,
)
from app.services.changes import Actor, ChangeFailed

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


@pytest.mark.acceptance("T-CAM-01")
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


@pytest.mark.acceptance("T-RES-04")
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


@pytest.mark.acceptance("T-RES-04")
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


# What is announced (§9.3): changes only, in the same transaction


@pytest.fixture
def announced(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    """Every announcement, in order: ("camera" | "analytics", its fields).

    The real announce still runs (its delivery-log rows are written); the
    NOTIFY itself is tested with real commits in test_analytics_announce.py.
    """
    calls: list[tuple[str, dict[str, Any]]] = []
    for name, kind in [
        ("announce_camera_status", "camera"),
        ("announce_analytics_status", "analytics"),
    ]:
        real = getattr(analytics_service, name)

        async def recording(
            session: AsyncSession,
            *,
            _real: Any = real,
            _kind: str = kind,
            **fields: Any,
        ) -> None:
            calls.append((_kind, fields))
            await _real(session, **fields)

        monkeypatch.setattr(analytics_service, name, recording)
    return calls


def analytics(
    status: AnalyticsStatus,
    reason: AnalyticsLossReason | NoHeartbeatYet | None = None,
    at: datetime = NOW,
) -> tuple[str, dict[str, Any]]:
    return ("analytics", {"status": status, "reason": reason, "changed_at": at})


def node_named(node_id: str, message: dict[str, Any]) -> dict[str, Any]:
    return message | {"node_id": node_id}


async def test_first_heartbeat_ever_makes_analytics_available(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    await apply(db_session, online())
    await apply(db_session, online(), at=LATER)  # no change: nothing

    assert announced == [analytics(AnalyticsStatus.AVAILABLE)]


async def test_will_and_return_are_announced(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    await apply(db_session, online())
    back = LATER + timedelta(seconds=5)

    await apply(db_session, will(), at=LATER)
    await apply(db_session, will(), at=LATER)  # already lost: nothing
    await apply(db_session, online(), at=back)

    assert announced == [
        analytics(AnalyticsStatus.AVAILABLE),
        analytics(AnalyticsStatus.LOST, AnalyticsLossReason.NODE_OFFLINE, LATER),
        analytics(AnalyticsStatus.AVAILABLE, at=back),
    ]


async def test_silence_is_announced_once_for_many_nodes(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    await apply(db_session, node_named("node-a", online()))
    await apply(db_session, node_named("node-b", online()))
    announced.clear()
    check = NOW + timedelta(minutes=1)

    await mark_silent_nodes_lost(db_session, now=check, silence=timedelta(seconds=15))

    assert announced == [
        analytics(AnalyticsStatus.LOST, AnalyticsLossReason.HEARTBEAT_TIMEOUT, check)
    ]


async def test_analytics_is_back_only_when_every_node_is(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    await apply(db_session, node_named("node-a", online()))
    await apply(db_session, node_named("node-b", online()))
    announced.clear()
    times = [NOW + timedelta(seconds=n) for n in (1, 2, 3, 4)]

    await apply(db_session, node_named("node-a", will()), at=times[0])
    await apply(db_session, node_named("node-b", will()), at=times[1])
    await apply(db_session, node_named("node-a", online()), at=times[2])
    await apply(db_session, node_named("node-b", online()), at=times[3])

    # Lost with the first node; still lost while either one is.
    assert announced == [
        analytics(AnalyticsStatus.LOST, AnalyticsLossReason.NODE_OFFLINE, times[0]),
        analytics(AnalyticsStatus.AVAILABLE, at=times[3]),
    ]


async def test_a_new_node_while_another_is_lost_changes_nothing(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    await apply(db_session, node_named("node-a", online()))
    await apply(db_session, node_named("node-a", will()), at=LATER)
    announced.clear()

    await apply(db_session, node_named("node-b", online()), at=LATER)

    assert announced == []


async def test_camera_changes_are_announced(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    up = await make_camera("cam-01")
    down = await make_camera("cam-02")
    down.status = CameraStatus.ONLINE
    down.last_seen_at = NOW - timedelta(minutes=1)
    await db_session.flush()

    await apply(db_session, online(cameras=cameras(cam_02="offline", cam_01="online")))
    await apply(
        db_session,
        online(cameras=cameras(cam_02="offline", cam_01="online")),
        at=LATER,
    )

    cameras_announced = [fields for kind, fields in announced if kind == "camera"]
    # In code order; the second heartbeat changed nothing.
    assert cameras_announced == [
        {
            "camera_id": up.id,
            "status": CameraStatus.ONLINE,
            "last_seen_at": NOW,
            "changed_at": NOW,
        },
        {
            "camera_id": down.id,
            "status": CameraStatus.OFFLINE,
            "last_seen_at": NOW - timedelta(minutes=1),
            "changed_at": NOW,
        },
    ]


@pytest.mark.acceptance("T-CAM-01")
async def test_a_dropped_camera_is_announced_offline(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    camera = await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))
    announced.clear()

    await apply(db_session, online(cameras=[]), at=LATER)

    assert announced == [
        (
            "camera",
            {
                "camera_id": camera.id,
                "status": CameraStatus.OFFLINE,
                "last_seen_at": NOW,
                "changed_at": LATER,
            },
        )
    ]


async def test_announcements_are_logged_for_every_role(
    db_session: AsyncSession, make_camera: MakeCamera
) -> None:
    # The real announce ran: one delivery-log row per role and message.
    await make_camera("cam-01")
    await apply(db_session, online(cameras=cameras(cam_01="online")))

    rows = (
        await db_session.execute(
            select(Notification.kind, func.count()).group_by(Notification.kind)
        )
    ).all()
    assert dict(rows) == {
        NotificationKind.CAMERA_STATUS: 3,
        NotificationKind.ANALYTICS_STATUS: 3,
    }


async def test_a_new_reason_while_lost_is_announced(
    db_session: AsyncSession, announced: list[tuple[str, dict[str, Any]]]
) -> None:
    # The screens show the reason of the node lost last, like the endpoint.
    await apply(db_session, node_named("node-a", online()))
    await apply(
        db_session,
        node_named("node-b", online()),
        # Seen later than node-a, so it is still online at offline_at.
        at=NOW + timedelta(seconds=30),
    )
    announced.clear()
    offline_at = NOW + timedelta(seconds=10)
    silent_at = NOW + timedelta(seconds=50)

    await apply(db_session, node_named("node-a", will()), at=offline_at)
    await mark_silent_nodes_lost(
        db_session, now=silent_at, silence=timedelta(seconds=15)
    )
    await apply(db_session, node_named("node-a", online()), at=silent_at)

    assert announced == [
        analytics(AnalyticsStatus.LOST, AnalyticsLossReason.NODE_OFFLINE, offline_at),
        analytics(
            AnalyticsStatus.LOST, AnalyticsLossReason.HEARTBEAT_TIMEOUT, silent_at
        ),
        # node-a back, node-b still lost by timeout: nothing new to show.
    ]


async def test_the_announced_state_is_kept(db_session: AsyncSession) -> None:
    await apply(db_session, online())
    await apply(db_session, will(), at=LATER)

    db_session.expire_all()
    state = await db_session.get(AnalyticsState, 1)
    assert state is not None
    assert (state.status, state.reason, state.changed_at) == (
        AnalyticsStatus.LOST,
        AnalyticsLossReason.NODE_OFFLINE,
        LATER,
    )


async def test_a_camera_moved_to_another_node_stays_online(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    # node-b took cam-01 over; node-a's next heartbeat no longer lists it.
    await make_camera("cam-01")
    await apply(
        db_session, node_named("node-a", online(cameras=cameras(cam_01="online")))
    )
    await apply(
        db_session, node_named("node-b", online(cameras=cameras(cam_01="online")))
    )
    announced.clear()

    await apply(db_session, node_named("node-a", online(cameras=[])), at=LATER)

    assert announced == []
    assert (await camera_row(db_session, "cam-01")).status is CameraStatus.ONLINE


@pytest.mark.parametrize(
    "other",
    [
        pytest.param("offline", id="other-node-reports-it-offline"),
        pytest.param("lost", id="other-node-is-lost"),
    ],
)
async def test_a_dropped_camera_goes_offline_unless_watched_elsewhere(
    db_session: AsyncSession, make_camera: MakeCamera, other: str
) -> None:
    await make_camera("cam-01")
    status = "online" if other == "lost" else "offline"
    await apply(
        db_session, node_named("node-b", online(cameras=cameras(cam_01=status)))
    )
    if other == "lost":
        await apply(db_session, node_named("node-b", will()))
    # node-a's report comes last, so the camera is online before the drop.
    await apply(
        db_session, node_named("node-a", online(cameras=cameras(cam_01="online")))
    )
    assert (await camera_row(db_session, "cam-01")).status is CameraStatus.ONLINE

    await apply(db_session, node_named("node-a", online(cameras=[])), at=LATER)

    assert (await camera_row(db_session, "cam-01")).status is CameraStatus.OFFLINE


# Analytics as a whole


def state(
    status: str, reason: AnalyticsLossReason | None = None, at: int = 0
) -> NodeState:
    return NodeState(AnalyticsNodeStatus(status), reason, NOW + timedelta(seconds=at))


@pytest.mark.parametrize(
    ("nodes", "expected"),
    [
        pytest.param([], (AnalyticsStatus.LOST, None), id="never-seen"),
        pytest.param(
            [state("online"), state("online")],
            (AnalyticsStatus.AVAILABLE, None),
            id="all-online",
        ),
        pytest.param(
            [state("online"), state("lost", AnalyticsLossReason.NODE_OFFLINE)],
            (AnalyticsStatus.LOST, AnalyticsLossReason.NODE_OFFLINE),
            id="one-lost",
        ),
        pytest.param(
            [
                state("lost", AnalyticsLossReason.NODE_OFFLINE, at=1),
                state("lost", AnalyticsLossReason.HEARTBEAT_TIMEOUT, at=9),
                state("lost", AnalyticsLossReason.NODE_OFFLINE, at=5),
            ],
            (AnalyticsStatus.LOST, AnalyticsLossReason.HEARTBEAT_TIMEOUT),
            id="reason-of-the-last-lost",
        ),
    ],
)
def test_overall(
    nodes: list[NodeState],
    expected: tuple[AnalyticsStatus, AnalyticsLossReason | None],
) -> None:
    assert overall(nodes) == expected


# Removing a retired node (Administrator)


@pytest.fixture
async def admin(db_session: AsyncSession) -> Actor:
    user = User(login="admin-1", password_hash="x", role=Role.ADMINISTRATOR)
    db_session.add(user)
    await db_session.flush()
    return Actor(id=user.id, role=Role.ADMINISTRATOR, request_id="req-7")


async def lose(session: AsyncSession, node_id: str) -> None:
    await apply(session, node_named(node_id, will()))


async def test_removing_the_lost_node_brings_analytics_back(
    db_session: AsyncSession,
    admin: Actor,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    await apply(db_session, node_named("node-a", online()))
    await apply(db_session, node_named("node-old", online()))
    await lose(db_session, "node-old")
    announced.clear()

    await remove_node(db_session, "node-old", actor=admin, now=LATER)

    assert await db_session.get(AnalyticsNode, "node-old") is None
    assert announced == [analytics(AnalyticsStatus.AVAILABLE, at=LATER)]
    (entry,) = await db_session.scalars(
        select(AuditEntry).where(AuditEntry.action == "ml_node.remove")
    )
    assert (entry.object_type, entry.object_id) == (AuditObjectType.ML_NODE, "node-old")
    assert (entry.actor_id, entry.result) == (admin.id, AuditResult.SUCCESS)
    assert entry.access_context == {"request_id": "req-7"}


async def test_removing_the_last_node_is_no_heartbeat_yet(
    db_session: AsyncSession,
    admin: Actor,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    # Lost because of the node, now lost because there is none.
    await apply(db_session, online())
    await lose(db_session, "ml-node-1")
    announced.clear()

    await remove_node(db_session, "ml-node-1", actor=admin, now=LATER)

    assert announced == [analytics(AnalyticsStatus.LOST, NO_HEARTBEAT_YET, at=LATER)]


async def test_an_online_node_is_not_removed(
    db_session: AsyncSession, admin: Actor
) -> None:
    # It would come back with its next heartbeat anyway.
    await apply(db_session, online())

    with pytest.raises(ChangeFailed) as refused:
        await remove_node(db_session, "ml-node-1", actor=admin, now=LATER)

    assert (refused.value.status, refused.value.code) == (409, "NODE_ONLINE")
    assert (await node(db_session)).status is AnalyticsNodeStatus.ONLINE


async def test_an_unknown_node_is_not_found(
    db_session: AsyncSession, admin: Actor
) -> None:
    with pytest.raises(ChangeFailed) as refused:
        await remove_node(db_session, "ml-node-9", actor=admin, now=LATER)

    assert (refused.value.status, refused.value.code) == (404, "NOT_FOUND")


async def test_its_cameras_go_offline_unless_watched_elsewhere(
    db_session: AsyncSession,
    make_camera: MakeCamera,
    admin: Actor,
    announced: list[tuple[str, dict[str, Any]]],
) -> None:
    for code in ("cam-01", "cam-02"):
        await make_camera(code)
    await apply(
        db_session,
        node_named(
            "node-old", online(cameras=cameras(cam_01="online", cam_02="online"))
        ),
    )
    await lose(db_session, "node-old")  # cameras keep their last status
    await apply(
        db_session, node_named("node-new", online(cameras=cameras(cam_02="online")))
    )
    announced.clear()

    await remove_node(db_session, "node-old", actor=admin, now=LATER)

    assert (await camera_row(db_session, "cam-01")).status is CameraStatus.OFFLINE
    assert (await camera_row(db_session, "cam-02")).status is CameraStatus.ONLINE
    cam_01 = await camera_row(db_session, "cam-01")
    (camera, fields), (kind, _) = announced
    assert (camera, fields["camera_id"], fields["status"]) == (
        "camera",
        cam_01.id,
        CameraStatus.OFFLINE,
    )
    assert kind == "analytics"


async def test_a_removed_node_that_comes_back_is_new(
    db_session: AsyncSession, admin: Actor
) -> None:
    await apply(db_session, online())
    await lose(db_session, "ml-node-1")
    await remove_node(db_session, "ml-node-1", actor=admin, now=LATER)

    back = LATER + timedelta(seconds=5)
    applied = await apply(db_session, online(), at=back)

    assert applied.node_status is AnalyticsNodeStatus.ONLINE
    assert (await node(db_session)).status_changed_at == back
