"""Diagnostics over HTTP (SRS §8.10, §10 row 25)."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    AnalyticsNode,
    AuditEntry,
    Camera,
    ClockSkewRecord,
    DeadLetter,
    Timer,
)
from app.domain.analytics import AnalyticsNodeStatus
from app.domain.audit import AuditResult
from app.domain.incident import Role, TimerKind
from app.domain.worker import WorkerName
from app.services.worker_status import save_worker_status

Headers = Callable[[Role], Awaitable[dict[str, str]]]
Sessions = async_sessionmaker[AsyncSession]

DIAGNOSTICS = "/api/v1/diagnostics"
SKEWED_EVENT = uuid.UUID("7d1e3c4b-5a6f-4e8d-9c0b-1a2b3c4d5e6f")


async def some_of_everything(session: AsyncSession, incident_id: uuid.UUID) -> datetime:
    """Adds one of each; returns the time used. Taken now, not at import:
    the events worker must look like it is running when the test runs."""
    now = datetime.now(UTC)
    session.add_all(
        [
            Timer(
                incident_id=incident_id,
                kind=TimerKind.ESCALATION,
                deadline_at=now - timedelta(minutes=1),
            ),
            DeadLetter(
                received_at=now - timedelta(minutes=2),
                topic="videoanalytics/v1/cameras/cam-09/events",
                failure_code="UNKnowN_CAMERA",
                payload_hash="b" * 64,
            ),
            AnalyticsNode(
                node_id="ml-node-1",
                run_id="ml-node-1-run-7",
                status=AnalyticsNodeStatus.ONLINE,
                status_changed_at=now,
                last_seen_at=now,
                last_sent_at=now - timedelta(seconds=3),
                model_version="fight-1.3.0",
                cameras=[
                    {"camera_id": "cam-01", "status": "online", "rules": {"fire": "on"}}
                ],
                dropped_stale=2,
            ),
        ]
    )
    await save_worker_status(
        session,
        WorkerName.EVENTS,
        started_at=now - timedelta(hours=1),
        now=now,
        broker_connected=True,
        last_event_at=now - timedelta(seconds=30),
    )
    camera = await session.scalar(select(Camera))
    assert camera is not None
    session.add(
        ClockSkewRecord(
            camera_id=camera.id,
            event_id=SKEWED_EVENT,
            occurred_at=now - timedelta(seconds=63),
            received_at=now - timedelta(seconds=60),
        )
    )
    await session.flush()
    return now


async def get_diagnostics(
    client: AsyncClient, headers_for: Headers, role: Role
) -> dict[str, Any]:
    response = await client.get(DIAGNOSTICS, headers=await headers_for(role))
    assert response.status_code == 200
    body: dict[str, Any] = response.json()
    return body


async def test_administrator_sees_everything(
    client: AsyncClient,
    headers_for: Headers,
    db_session: AsyncSession,
    incident_id: uuid.UUID,
) -> None:
    now = await some_of_everything(db_session, incident_id)

    body = await get_diagnostics(client, headers_for, Role.ADMINISTRATOR)

    datetime.fromisoformat(body["checked_at"])
    assert body["timers"]["late"] == 1
    assert [
        (d["failure_code"], d["total"], d["last_hour"]) for d in body["dead_letters"]
    ] == [("UNKnowN_CAMERA", 1, 1)]
    events, timers, archive = body["workers"]
    assert (events["worker"], events["running"], events["broker_connected"]) == (
        "events",
        True,
        True,
    )
    # BE-FR-09: the last received event time.
    assert datetime.fromisoformat(events["last_event_at"]) == now - timedelta(
        seconds=30
    )
    assert (timers["worker"], timers["running"], timers["reported_at"]) == (
        "timers",
        False,
        None,
    )
    assert (archive["worker"], archive["running"]) == ("archive", False)
    skew = body["clock_skew"]
    assert skew["warn_seconds"] == 2  # CLOCK_SKEW_WARN_SECONDS default
    assert datetime.fromisoformat(skew["since"]) == datetime.fromisoformat(
        body["checked_at"]
    ) - timedelta(hours=24)
    (camera,) = skew["cameras"]
    assert (camera["camera_code"], camera["records"]) == ("cam-01", 1)
    assert camera["largest_skew_seconds"] == 3.0
    received = now - timedelta(seconds=60)
    # Its hour only (UTC): the exact time could place an incident.
    assert datetime.fromisoformat(camera["last_hour"]) == received.replace(
        minute=0, second=0, microsecond=0
    )
    (node,) = body["ml_nodes"]
    assert node == {
        "node_id": "ml-node-1",
        "run_id": "ml-node-1-run-7",
        "status": "online",
        "lost_reason": None,
        "last_seen_at": node["last_seen_at"],
        "model_version": "fight-1.3.0",
        "clock_skew_seconds": 3.0,
        "clock_skew_warning": True,  # above CLOCK_SKEW_WARN_SECONDS (2)
        "dropped_stale": 2,
        "cameras": [
            {"camera_id": "cam-01", "status": "online", "rules": {"fire": "on"}}
        ],
    }


async def test_head_of_security_sees_the_incident_related_part(
    client: AsyncClient,
    headers_for: Headers,
    db_session: AsyncSession,
    incident_id: uuid.UUID,
) -> None:
    await some_of_everything(db_session, incident_id)

    response = await client.get(
        DIAGNOSTICS, headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    body = response.json()
    assert body["timers"]["late"] == 1
    assert len(body["dead_letters"]) == 1
    # Camera and system details are the Administrator's (row 25).
    assert (body["workers"], body["ml_nodes"], body["clock_skew"]) == (
        None,
        None,
        None,
    )
    for hidden in ("ml-node-1", "cam-01", "run-7"):
        assert hidden not in response.text


async def test_nothing_names_an_incident(
    client: AsyncClient,
    headers_for: Headers,
    db_session: AsyncSession,
    incident_id: uuid.UUID,
) -> None:
    # Counts only: no incident ids, no topics, no payload hashes.
    await some_of_everything(db_session, incident_id)

    for role in (Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR):
        response = await client.get(DIAGNOSTICS, headers=await headers_for(role))
        # The skew summary never names the event (it leads to the incident).
        for hidden in (str(incident_id), "cam-09", "b" * 64, str(SKEWED_EVENT)):
            assert hidden not in response.text


async def test_empty_system(client: AsyncClient, headers_for: Headers) -> None:
    body = await get_diagnostics(client, headers_for, Role.ADMINISTRATOR)

    assert body["timers"] == {"late": 0, "oldest_deadline_at": None}
    assert (body["dead_letters"], body["ml_nodes"]) == ([], [])
    assert [w["running"] for w in body["workers"]] == [False, False, False]
    assert body["clock_skew"]["cameras"] == []


async def test_not_logged_in_is_401(client: AsyncClient) -> None:
    response = await client.get(DIAGNOSTICS)

    assert response.status_code == 401


async def test_operator_is_refused_and_audited(
    live_client: AsyncClient,
    live_headers_for: Headers,
    live_sessions: Sessions,
) -> None:
    response = await live_client.get(
        DIAGNOSTICS, headers=await live_headers_for(Role.OPERATOR)
    )

    assert response.status_code == 403
    async with live_sessions() as session:
        (entry,) = await session.scalars(
            select(AuditEntry).where(AuditEntry.action == "auth.denied")
        )
    assert entry.result is AuditResult.DENIED
    # Either one would have been enough.
    assert entry.access_context["permission"] == (
        "health.view.incidents,health.view.system"
    )


@pytest.mark.parametrize("role", [Role.HEAD_OF_SECURITY, Role.ADMINISTRATOR])
async def test_allowed_roles(
    client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    await get_diagnostics(client, headers_for, role)
