"""Analytics status over HTTP (SRS §9.3, §15 F1, T-RES-04)."""

from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.config import Settings
from app.db.models import AnalyticsNode, AuditEntry
from app.domain.analytics import AnalyticsLossReason, AnalyticsNodeStatus
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role
from app.services.analytics import sync_analytics

Headers = Callable[[Role], Awaitable[dict[str, str]]]

STATUS = "/api/v1/analytics/status"
NOW = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
SYNCED = NOW + timedelta(seconds=30)
# Never in a response: diagnostics, not for the screens.
RUN_ID = "ml-node-1-run-secret-7f3a"
RULE_STATE = "off: no weights /opt/ml/weights/fire.pt"


def node(
    node_id: str, lost: AnalyticsLossReason | None = None, at: int = 0
) -> AnalyticsNode:
    return AnalyticsNode(
        node_id=node_id,
        run_id=RUN_ID,
        status=AnalyticsNodeStatus.LOST if lost else AnalyticsNodeStatus.ONLINE,
        lost_reason=lost,
        status_changed_at=NOW + timedelta(seconds=at),
        last_seen_at=NOW - timedelta(seconds=20),
        last_sent_at=NOW - timedelta(seconds=21),
        model_version="fight-1.3.0",
        cameras=[
            {"camera_id": "cam-01", "status": "online", "rules": {"fire": RULE_STATE}}
        ],
        dropped_stale=4,
    )


async def saved(session: AsyncSession, *nodes: AnalyticsNode) -> None:
    """Saves the nodes the way the workers do: then analytics is synced."""
    session.add_all(nodes)
    await session.flush()
    await sync_analytics(session, now=SYNCED)


async def get_status(
    client: AsyncClient, headers_for: Headers, role: Role = Role.OPERATOR
) -> Any:
    response = await client.get(STATUS, headers=await headers_for(role))
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize(
    "role", [Role.OPERATOR, Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR]
)
async def test_every_role_sees_it(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    # The banner is for every screen; the Administrator too (§9.4).
    await get_status(client, headers_for, role)


async def test_not_logged_in_is_401(client: AsyncClient) -> None:
    response = await client.get(STATUS)
    assert response.status_code == 401


async def test_before_any_heartbeat_analytics_is_lost(
    client: AsyncClient, headers_for: Headers
) -> None:
    # E.g. just after a start, before ML is up: not "available".
    body = await get_status(client, headers_for)

    assert (body["status"], body["reason"], body["nodes"]) == (
        "lost",
        "no_heartbeat_yet",
        [],
    )
    datetime.fromisoformat(body["changed_at"])  # set by the migration


async def test_node_is_shown_and_nothing_else(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    await saved(db_session, node("ml-node-1"))

    body = await get_status(client, headers_for, Role.ADMINISTRATOR)

    assert body == {
        "status": "available",
        "reason": None,
        "changed_at": "2026-12-07T09:00:30Z",
        "nodes": [
            {
                "node_id": "ml-node-1",
                "status": "online",
                "lost_reason": None,
                "status_changed_at": "2026-12-07T09:00:00Z",
                "last_seen_at": "2026-12-07T08:59:40Z",
                "model_version": "fight-1.3.0",
            }
        ],
    }


async def test_no_diagnostics_reach_the_screens(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    await saved(db_session, node("ml-node-1"))

    response = await client.get(STATUS, headers=await headers_for(Role.OPERATOR))

    for hidden in (RUN_ID, RULE_STATE, "cam-01", "dropped_stale", "last_sent_at"):
        assert hidden not in response.text


@pytest.mark.acceptance("T-RES-04")
async def test_one_lost_node_makes_analytics_lost(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    await saved(
        db_session,
        node("node-b", lost=AnalyticsLossReason.HEARTBEAT_TIMEOUT, at=5),
        node("node-a"),
        node("node-c", lost=AnalyticsLossReason.NODE_OFFLINE, at=2),
    )

    body = await get_status(client, headers_for)

    # The reason of the node lost last; nodes in node_id order.
    assert (body["status"], body["reason"]) == ("lost", "heartbeat_timeout")
    assert [(n["node_id"], n["status"], n["lost_reason"]) for n in body["nodes"]] == [
        ("node-a", "online", None),
        ("node-b", "lost", "heartbeat_timeout"),
        ("node-c", "lost", "node_offline"),
    ]


async def test_status_is_what_was_last_announced(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    # Read from analytics_state, the same row the announcements compare
    # with: a node row changed without a sync does not show by itself.
    await saved(db_session, node("ml-node-1"))
    db_session.add(node("ml-node-2", lost=AnalyticsLossReason.NODE_OFFLINE))
    await db_session.flush()

    body = await get_status(client, headers_for)

    assert (body["status"], body["reason"]) == ("available", None)
    assert len(body["nodes"]) == 2


# Removing a retired node (Administrator)


def nodes_url(node_id: str) -> str:
    return f"/api/v1/analytics/nodes/{node_id}"


async def test_administrator_removes_a_lost_node(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    await saved(
        db_session,
        node("node-a"),
        node("node-old", lost=AnalyticsLossReason.HEARTBEAT_TIMEOUT),
    )
    assert (await get_status(client, headers_for))["status"] == "lost"

    response = await client.delete(
        nodes_url("node-old"), headers=await headers_for(Role.ADMINISTRATOR)
    )

    assert (response.status_code, response.content) == (204, b"")
    body = await get_status(client, headers_for)
    assert (body["status"], body["reason"]) == ("available", None)
    assert [n["node_id"] for n in body["nodes"]] == ["node-a"]


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_only_the_administrator_removes_nodes(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    response = await client.delete(
        nodes_url("ml-node-1"), headers=await headers_for(role)
    )

    assert response.status_code == 403


async def test_removing_needs_a_login(client: AsyncClient) -> None:
    response = await client.delete(nodes_url("ml-node-1"))

    assert response.status_code == 401


# Refusals roll the request's session back; their audit entries are checked
# with real commits.

Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def live_nodes(
    live_sessions: Sessions, migrated_db: Settings
) -> AsyncIterator[Sessions]:
    try:
        yield live_sessions
    finally:
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE analytics_nodes, notifications CASCADE")
                )
                await connection.execute(
                    text(
                        "UPDATE analytics_state SET status = 'lost', "
                        "reason = NULL, changed_at = now()"
                    )
                )
        finally:
            await owner.dispose()


async def removals(sessions: Sessions) -> list[AuditEntry]:
    async with sessions() as session:
        return list(
            await session.scalars(
                select(AuditEntry).where(AuditEntry.action == "ml_node.remove")
            )
        )


@pytest.mark.parametrize(
    ("path_id", "stored", "status", "code", "result", "object_id"),
    [
        pytest.param(
            "ml-node-1",
            True,
            409,
            "NODE_ONLINE",
            AuditResult.FAILED,
            "ml-node-1",
            id="online",
        ),
        pytest.param(
            "ml-node-9",
            False,
            404,
            "NOT_FOUND",
            AuditResult.DENIED,
            "ml-node-9",
            id="unknown",
        ),
        # Not a node id at all: never stored in the audit as is.
        pytest.param(
            "bad%20id",
            False,
            404,
            "NOT_FOUND",
            AuditResult.DENIED,
            None,
            id="malformed",
        ),
    ],
)
async def test_refusals_are_audited(
    live_client: AsyncClient,
    live_headers_for: Headers,
    live_nodes: Sessions,
    path_id: str,
    stored: bool,
    status: int,
    code: str,
    result: AuditResult,
    object_id: str | None,
) -> None:
    if stored:
        async with live_nodes() as session:
            await saved(session, node("ml-node-1"))
            await session.commit()

    response = await live_client.delete(
        nodes_url(path_id), headers=await live_headers_for(Role.ADMINISTRATOR)
    )

    assert (response.status_code, response.json()["error"]["code"]) == (status, code)
    (entry,) = await removals(live_nodes)
    assert (entry.result, entry.reason) == (result, code)
    assert (entry.object_type, entry.object_id) == (AuditObjectType.ML_NODE, object_id)
    if stored:
        async with live_nodes() as session:
            assert await session.get(AnalyticsNode, "ml-node-1") is not None


async def test_success_is_audited(
    live_client: AsyncClient, live_headers_for: Headers, live_nodes: Sessions
) -> None:
    async with live_nodes() as session:
        await saved(session, node("ml-node-1", lost=AnalyticsLossReason.NODE_OFFLINE))
        await session.commit()

    response = await live_client.delete(
        nodes_url("ml-node-1"), headers=await live_headers_for(Role.ADMINISTRATOR)
    )

    assert response.status_code == 204
    (entry,) = await removals(live_nodes)
    assert (entry.result, entry.object_id) == (AuditResult.SUCCESS, "ml-node-1")
    assert entry.actor_role is Role.ADMINISTRATOR


@pytest.mark.parametrize(
    ("path_id", "object_id"),
    [("ml-node-1", "ml-node-1"), ("bad%20id", None)],
)
async def test_a_denied_removal_is_filed_under_the_node(
    live_client: AsyncClient,
    live_headers_for: Headers,
    live_nodes: Sessions,
    path_id: str,
    object_id: str | None,
) -> None:
    # "Everything about node X" shows the attempt too (BE-FR-76).
    response = await live_client.delete(
        nodes_url(path_id), headers=await live_headers_for(Role.OPERATOR)
    )

    assert response.status_code == 403
    async with live_nodes() as session:
        (entry,) = await session.scalars(
            select(AuditEntry).where(AuditEntry.action == "auth.denied")
        )
    assert (entry.object_type, entry.object_id) == (AuditObjectType.ML_NODE, object_id)
    assert entry.access_context["permission"] == "ml_nodes.manage"
