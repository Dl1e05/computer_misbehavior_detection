"""The analytics_nodes table (SRS §15 F1)."""

from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import select, text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AnalyticsNode
from app.domain.analytics import (
    AnalyticsLossReason,
    AnalyticsNodeStatus,
    node_id_valid,
)

SEEN = datetime(2026, 12, 5, 9, 0, 0, tzinfo=UTC)
SENT = datetime(2026, 12, 5, 8, 59, 59, 480000, tzinfo=UTC)


def make_node(node_id: str = "ml-node-1", **fields: Any) -> AnalyticsNode:
    values: dict[str, Any] = {
        "node_id": node_id,
        "run_id": "ml-node-1-20261121T050112Z-7f3a",
        "status": AnalyticsNodeStatus.ONLINE,
        "status_changed_at": SEEN,
        "last_seen_at": SEEN,
    } | fields
    return AnalyticsNode(**values)


async def test_node_round_trips_with_defaults(db_session: AsyncSession) -> None:
    db_session.add(make_node(last_sent_at=SENT, model_version="yolo11n-2026.11"))
    await db_session.flush()
    db_session.expire_all()

    stored = await db_session.scalar(
        select(AnalyticsNode).where(AnalyticsNode.node_id == "ml-node-1")
    )

    assert stored is not None
    assert stored.status is AnalyticsNodeStatus.ONLINE
    assert stored.lost_reason is None
    assert stored.last_seen_at == SEEN
    assert stored.last_sent_at == SENT
    assert stored.model_version == "yolo11n-2026.11"
    assert stored.cameras == []
    assert stored.dropped_stale is None


async def test_cameras_keep_what_ml_sent(db_session: AsyncSession) -> None:
    cameras = [
        {"camera_id": "cam-01", "status": "online", "rules": {"fight": "on"}},
        {"camera_id": "cam-03", "status": "offline", "rules": {"fire": "off: no"}},
    ]
    db_session.add(make_node(cameras=cameras, dropped_stale=3))
    await db_session.flush()
    db_session.expire_all()

    stored = await db_session.get(AnalyticsNode, "ml-node-1")

    assert stored is not None
    assert stored.cameras == cameras
    assert stored.dropped_stale == 3


async def test_a_lost_node_keeps_its_reason(db_session: AsyncSession) -> None:
    node = make_node()
    db_session.add(node)
    await db_session.flush()

    node.status = AnalyticsNodeStatus.LOST
    node.lost_reason = AnalyticsLossReason.HEARTBEAT_TIMEOUT
    await db_session.flush()
    db_session.expire_all()

    stored = await db_session.get(AnalyticsNode, "ml-node-1")
    assert stored is not None
    assert stored.status is AnalyticsNodeStatus.LOST
    assert stored.lost_reason is AnalyticsLossReason.HEARTBEAT_TIMEOUT


async def test_node_id_is_unique(db_session: AsyncSession) -> None:
    db_session.add(make_node())
    await db_session.flush()
    db_session.expunge_all()

    db_session.add(make_node())
    with pytest.raises(IntegrityError, match="pk_analytics_nodes"):
        await db_session.flush()


@pytest.mark.parametrize(
    "status, reason",
    [
        pytest.param(AnalyticsNodeStatus.LOST, None, id="lost-without-reason"),
        pytest.param(
            AnalyticsNodeStatus.ONLINE,
            AnalyticsLossReason.NODE_OFFLINE,
            id="online-with-reason",
        ),
    ],
)
async def test_reason_goes_with_lost_only(
    db_session: AsyncSession,
    status: AnalyticsNodeStatus,
    reason: AnalyticsLossReason | None,
) -> None:
    db_session.add(make_node(status=status, lost_reason=reason))
    with pytest.raises(IntegrityError, match="ck_analytics_nodes_lost_reason_only"):
        await db_session.flush()


# Each value is checked against the app's rule too, so the database and the
# heartbeat parser cannot drift apart.
ID_VALUES = [
    "ml-node-1",
    "node.A:2_b-c",
    "x" * 128,
    "",
    "x" * 129,
    "ml node",
    "ml-node-1\n",
    "ml/node",
    "узел",
    "ml-node-1'",
]


@pytest.mark.parametrize("column", ["node_id", "run_id"])
@pytest.mark.parametrize("value", ID_VALUES, ids=repr)
async def test_ids_follow_mls_format(
    db_session: AsyncSession, column: str, value: str
) -> None:
    db_session.add(make_node(**{column: value}))

    if node_id_valid(value):
        await db_session.flush()
    else:
        with pytest.raises(IntegrityError, match=f"ck_analytics_nodes_{column}"):
            await db_session.flush()


async def test_unknown_status_is_refused(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError, match="ck_analytics_nodes_analyticsnodestatus"):
        await db_session.execute(
            text(
                "INSERT INTO analytics_nodes "
                "(node_id, run_id, status, status_changed_at, last_seen_at) "
                "VALUES ('ml-node-1', 'run-1', 'gone', now(), now())"
            )
        )


async def test_cameras_must_be_a_list(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError, match="ck_analytics_nodes_cameras_is_array"):
        await db_session.execute(
            text(
                "INSERT INTO analytics_nodes "
                "(node_id, run_id, status, status_changed_at, last_seen_at, cameras) "
                "VALUES ('ml-node-1', 'run-1', 'online', now(), now(), '{}'::jsonb)"
            )
        )


async def test_dropped_stale_is_not_negative(db_session: AsyncSession) -> None:
    db_session.add(make_node(dropped_stale=-1))
    with pytest.raises(IntegrityError, match="ck_analytics_nodes_dropped_stale"):
        await db_session.flush()


async def test_the_app_can_remove_a_node(db_session: AsyncSession) -> None:
    # db_session uses the app's limited login: the default privileges cover
    # the new table.
    db_session.add(make_node())
    await db_session.flush()

    await db_session.execute(text("DELETE FROM analytics_nodes"))

    count = await db_session.scalar(text("SELECT count(*) FROM analytics_nodes"))
    assert count == 0


# analytics_state: exactly one row, read and updated only


@pytest.mark.parametrize(
    ("statement", "error"),
    [
        pytest.param(
            "INSERT INTO analytics_state (id, status, changed_at) "
            "VALUES (2, 'lost', now())",
            "permission denied for table analytics_state",
            id="insert",
        ),
        pytest.param(
            "DELETE FROM analytics_state",
            "permission denied for table analytics_state",
            id="delete",
        ),
    ],
)
async def test_the_app_cannot_add_or_remove_the_state_row(
    db_session: AsyncSession, statement: str, error: str
) -> None:
    with pytest.raises(DBAPIError, match=error):
        await db_session.execute(text(statement))


async def test_the_state_starts_lost_without_a_reason(db_session: AsyncSession) -> None:
    # No ML node has sent a heartbeat yet.
    row = (
        await db_session.execute(text("SELECT id, status, reason FROM analytics_state"))
    ).all()
    assert row == [(1, "lost", None)]


async def test_available_has_no_reason(db_session: AsyncSession) -> None:
    with pytest.raises(IntegrityError, match="ck_analytics_state_reason_only"):
        await db_session.execute(
            text(
                "UPDATE analytics_state SET status = 'available', "
                "reason = 'node_offline'"
            )
        )
