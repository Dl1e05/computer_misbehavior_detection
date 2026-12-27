"""The incident feed, card, history and escalations over HTTP (SRS §8.4)."""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import ROLE_PERMISSIONS, Permission
from app.db.models import (
    AuditEntry,
    Camera,
    Escalation,
    Incident,
    Participant,
    User,
)
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import IncidentStatus, IncidentType, Role, severity_for

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
FEED = "/api/v1/incidents"
# A stream address with a password: it must never reach a response.
SECRET_SOURCE = "rtsp://admin:camera-secret-42@10.0.0.5/stream"


Headers = Callable[[Role], Awaitable[dict[str, str]]]


@pytest.fixture
async def camera(db_session: AsyncSession, camera_id: uuid.UUID) -> Camera:
    found = await db_session.get_one(Camera, camera_id)
    found.source_ref = SECRET_SOURCE
    await db_session.flush()
    return found


Make = Callable[..., Awaitable[Incident]]


@pytest.fixture
def make(db_session: AsyncSession, camera: Camera, zone_id: uuid.UUID) -> Make:
    async def create(
        incident_type: IncidentType = IncidentType.FALL,
        minutes: float = 0,
        status: IncidentStatus = IncidentStatus.NEW,
    ) -> Incident:
        incident = Incident(
            incident_type=incident_type,
            severity=severity_for(incident_type),
            status=status,
            camera_id=camera.id,
            zone_id=zone_id if incident_type is IncidentType.ZONE_INTRUSION else None,
            occurred_at=T0 + timedelta(minutes=minutes),
            created_received_at=T0 + timedelta(minutes=minutes),
            model_version="test-model-1",
            measures="Guards sent" if status is IncidentStatus.CLOSED else None,
        )
        db_session.add(incident)
        await db_session.flush()
        return incident

    return create


# Who may look


@pytest.mark.parametrize(
    ("role", "status"),
    [
        (Role.OPERATOR, 200),
        (Role.HEAD_OF_SECURITY, 200),
        (Role.ADMINISTRATOR, 403),  # SRS §10 row 6
    ],
)
async def test_feed_is_for_operator_and_head_of_security(
    client: AsyncClient, headers_for: Headers, role: Role, status: int
) -> None:
    response = await client.get(FEED, headers=await headers_for(role))
    assert response.status_code == status


async def test_feed_needs_a_login(client: AsyncClient) -> None:
    assert (await client.get(FEED)).status_code == 401


async def test_administrator_learns_nothing_about_an_incident(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    # 403 for a real incident as for a made-up one: no hint it exists.
    real = await make()
    admin = await headers_for(Role.ADMINISTRATOR)
    response = await client.get(f"{FEED}/{real.id}", headers=admin)
    assert response.status_code == 403


# The feed


async def test_feed_is_sorted_and_shaped(
    client: AsyncClient, headers_for: Headers, make: Make, camera: Camera
) -> None:
    fall = await make(IncidentType.FALL, 5)
    fire = await make(IncidentType.FIRE, 1)
    suspicion = await make(IncidentType.FIGHT, 3, IncidentStatus.SUSPECTED)

    response = await client.get(FEED, headers=await headers_for(Role.OPERATOR))

    body = response.json()
    assert [item["id"] for item in body["items"]] == [
        str(suspicion.id),
        str(fire.id),
        str(fall.id),
    ]
    assert body["next_cursor"] is None
    first = body["items"][0]
    assert first["suspected"] is True
    assert first["camera"] == {
        "id": str(camera.id),
        "code": "cam-01",
        "name": "Camera cam-01",
    }
    assert body["items"][1]["suspected"] is False
    assert SECRET_SOURCE not in response.text


async def test_feed_filters_from_the_query(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    new = await make(IncidentType.FALL, 1)
    taken = await make(IncidentType.FALL, 2, IncidentStatus.IN_PROGRESS)
    # Each of these is dropped by exactly one filter, so each filter counts.
    await make(IncidentType.FALL, 4, IncidentStatus.FALSE_ALARM)  # status
    await make(IncidentType.FIRE, 3)  # type
    await make(IncidentType.FALL, 30)  # time

    response = await client.get(
        FEED,
        headers=await headers_for(Role.OPERATOR),
        params={
            "status": ["NEW", "IN_PROGRESS"],
            "incident_type": "fall",
            "from": (T0 + timedelta(minutes=1)).isoformat(),
            "to": (T0 + timedelta(minutes=10)).isoformat(),
        },
    )

    assert [item["id"] for item in response.json()["items"]] == [
        str(taken.id),
        str(new.id),
    ]


async def test_feed_pages_through_the_api(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    made = [await make(IncidentType.FALL, minutes) for minutes in range(5)]
    operator = await headers_for(Role.OPERATOR)

    shown: list[str] = []
    cursor = None
    while True:
        params: dict[str, str | int] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        body = (await client.get(FEED, headers=operator, params=params)).json()
        shown += [item["id"] for item in body["items"]]
        cursor = body["next_cursor"]
        if cursor is None:
            break

    assert shown == [str(incident.id) for incident in reversed(made)]


async def test_feed_newest_first_pages_through_the_api(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    fire = await make(IncidentType.FIRE, 1)
    fall = await make(IncidentType.FALL, 3)
    zone = await make(IncidentType.ZONE_INTRUSION, 2)
    operator = await headers_for(Role.OPERATOR)

    first = await client.get(
        FEED, headers=operator, params={"sort": "newest", "limit": 2}
    )
    cursor = first.json()["next_cursor"]
    rest = await client.get(
        FEED, headers=operator, params={"sort": "newest", "cursor": cursor}
    )
    # The same cursor in the default order is refused, not followed.
    mixed = await client.get(FEED, headers=operator, params={"cursor": cursor})

    shown = [item["id"] for item in first.json()["items"] + rest.json()["items"]]
    assert shown == [str(fall.id), str(zone.id), str(fire.id)]
    assert mixed.status_code == 400
    assert mixed.json()["error"]["details"] == {"fields": ["query.cursor"]}


async def test_feed_is_severity_first_unless_asked(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    fire = await make(IncidentType.FIRE, 1)
    fall = await make(IncidentType.FALL, 3)
    operator = await headers_for(Role.OPERATOR)

    for params in ({}, {"sort": "severity"}):
        body = (await client.get(FEED, headers=operator, params=params)).json()
        assert [item["id"] for item in body["items"]] == [str(fire.id), str(fall.id)]


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"sort": "oldest"}, id="unknown order"),
        pytest.param({"limit": 0}, id="limit 0"),
        pytest.param({"limit": 201}, id="limit over 200"),
        pytest.param({"cursor": "made-up"}, id="bad cursor"),
        pytest.param({"from": "2026-12-01T09:00:00"}, id="time without zone"),
        pytest.param({"status": "OPEN"}, id="unknown status"),
        pytest.param({"camera_id": "cam-01"}, id="camera code, not id"),
    ],
)
async def test_bad_query_is_a_validation_error(
    client: AsyncClient, headers_for: Headers, params: dict[str, str | int]
) -> None:
    response = await client.get(
        FEED, headers=await headers_for(Role.OPERATOR), params=params
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


# The card


async def test_card_has_its_parts_and_no_secrets(
    client: AsyncClient,
    db_session: AsyncSession,
    headers_for: Headers,
    make: Make,
    zone_id: uuid.UUID,
) -> None:
    incident = await make(IncidentType.ZONE_INTRUSION)
    db_session.add(
        Participant(
            incident_id=incident.id,
            run_id="run-1",
            track_id=4,
            confidence=0.8,
            bbox=[0.1, 0.2, 0.3, 0.4],
            snapshot_ref="snapshots/secret.jpg",
            model_version="test-model-1",
        )
    )
    await db_session.flush()

    response = await client.get(
        f"{FEED}/{incident.id}", headers=await headers_for(Role.OPERATOR)
    )

    assert response.status_code == 200
    body = response.json()
    assert body["zone"]["id"] == str(zone_id)
    assert body["participants"] == [
        {
            "id": body["participants"][0]["id"],
            "track_id": 4,
            "confidence": 0.8,
            "bbox": [0.1, 0.2, 0.3, 0.4],
            # No face from ML for it.
            "identification_status": None,
        }
    ]
    assert body["severity"] == "MEDIUM"
    assert body["clip"] is None
    assert body["decision_note"] is None
    assert SECRET_SOURCE not in response.text
    assert "snapshots/secret.jpg" not in response.text


async def test_card_shows_the_decision_note(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    incident = await make(status=IncidentStatus.FALSE_ALARM)
    incident.decision_note = "A cat, not a person."
    await db_session.flush()

    response = await client.get(
        f"{FEED}/{incident.id}", headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.json()["decision_note"] == "A cat, not a person."


@pytest.mark.parametrize(
    ("role", "status", "actions"),
    [
        (Role.OPERATOR, IncidentStatus.NEW, ["take_into_work"]),
        (Role.HEAD_OF_SECURITY, IncidentStatus.NEW, []),
        (Role.OPERATOR, IncidentStatus.IN_PROGRESS, ["confirm", "reject"]),
        (Role.HEAD_OF_SECURITY, IncidentStatus.CONFIRMED, ["close"]),
        (Role.OPERATOR, IncidentStatus.CONFIRMED, []),
        (Role.OPERATOR, IncidentStatus.SUSPECTED, []),
    ],
)
async def test_card_shows_the_callers_actions(
    client: AsyncClient,
    headers_for: Headers,
    make: Make,
    role: Role,
    status: IncidentStatus,
    actions: list[str],
) -> None:
    # BE-FR-22: by role and status; sorted, so the answer never changes.
    incident_type = (
        IncidentType.FIGHT if status is IncidentStatus.SUSPECTED else IncidentType.FALL
    )
    incident = await make(incident_type, status=status)

    response = await client.get(
        f"{FEED}/{incident.id}", headers=await headers_for(role)
    )

    assert response.json()["allowed_actions"] == actions


async def test_unknown_incident_is_not_found(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(
        f"{FEED}/{uuid.uuid4()}", headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


async def test_bad_incident_id_is_a_validation_error(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(
        f"{FEED}/not-an-id", headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 400


# History and escalations


def status_entry(
    incident: Incident, from_status: str | None, to_status: str, role: Role | None
) -> AuditEntry:
    return AuditEntry(
        actor_id=uuid.uuid4() if role else None,
        actor_role=role,
        action="incident.created" if from_status is None else "incident.transition",
        object_type=AuditObjectType.INCIDENT,
        object_id=str(incident.id),
        result=AuditResult.SUCCESS,
        access_context={"from_status": from_status, "to_status": to_status},
    )


async def test_history_lists_status_changes_in_order(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    incident = await make(IncidentType.FIGHT, status=IncidentStatus.IN_PROGRESS)
    other = await make()
    db_session.add_all(
        [
            status_entry(incident, None, "SUSPECTED", None),
            status_entry(incident, "SUSPECTED", "NEW", None),
            # Not status changes, or not this incident: left out.
            AuditEntry(
                actor_id=None,
                actor_role=None,
                action="incident.escalated",
                object_type=AuditObjectType.INCIDENT,
                object_id=str(incident.id),
                result=AuditResult.SUCCESS,
            ),
            status_entry(other, None, "NEW", None),
            status_entry(incident, "NEW", "IN_PROGRESS", Role.OPERATOR),
        ]
    )
    await db_session.flush()

    response = await client.get(
        f"{FEED}/{incident.id}/history", headers=await headers_for(Role.OPERATOR)
    )

    steps = [
        (entry["from_status"], entry["to_status"], entry["actor_role"])
        for entry in response.json()
    ]
    assert steps == [
        (None, "SUSPECTED", None),
        ("SUSPECTED", "NEW", None),
        ("NEW", "IN_PROGRESS", "OPERATOR"),
    ]


async def test_history_shows_only_what_happened(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    # A refused attempt is audited too (BE-FR-18) but changed nothing; a
    # broken entry is left out instead of failing the whole history.
    incident = await make(status=IncidentStatus.NEW)
    refused = status_entry(incident, "NEW", "CLOSED", Role.OPERATOR)
    refused.result = AuditResult.FAILED
    no_target = status_entry(incident, "NEW", "IN_PROGRESS", Role.OPERATOR)
    no_target.access_context = {"from_status": "NEW"}
    unknown_target = status_entry(incident, "NEW", "IN_PROGRESS", Role.OPERATOR)
    unknown_target.access_context = {"from_status": "NEW", "to_status": "OPEN"}
    db_session.add_all(
        [status_entry(incident, None, "NEW", None), refused, no_target, unknown_target]
    )
    await db_session.flush()

    response = await client.get(
        f"{FEED}/{incident.id}/history", headers=await headers_for(Role.OPERATOR)
    )

    assert response.status_code == 200
    assert [entry["to_status"] for entry in response.json()] == ["NEW"]


async def test_bad_cursor_error_matches_other_validation_errors(
    client: AsyncClient, headers_for: Headers
) -> None:
    # One shape for every 400 VALIDATION_ERROR, wherever it is found.
    operator = await headers_for(Role.OPERATOR)
    from_cursor = await client.get(FEED, headers=operator, params={"cursor": "x"})
    from_limit = await client.get(FEED, headers=operator, params={"limit": 0})

    cursor_error = from_cursor.json()["error"]
    limit_error = from_limit.json()["error"]
    assert cursor_error["message"] == limit_error["message"]
    assert cursor_error["details"] == {"fields": ["query.cursor"]}
    assert limit_error["details"] == {"fields": ["query.limit"]}


async def test_escalations_are_for_head_of_security(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    incident = await make()
    db_session.add(Escalation(incident_id=incident.id, level=1, raised_at=T0))
    await db_session.flush()

    response = await client.get(
        f"{FEED}/{incident.id}/escalations",
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.json() == [
        {
            "level": 1,
            "raised_at": "2026-12-01T09:00:00Z",
            "acknowledged_by": None,
            "acknowledged_at": None,
        }
    ]


async def test_operator_may_not_see_escalations(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    # SRS §10 row 9 ("No, proposed").
    incident = await make()
    response = await client.get(
        f"{FEED}/{incident.id}/escalations", headers=await headers_for(Role.OPERATOR)
    )
    assert response.status_code == 403


@pytest.mark.parametrize("path", ["history", "escalations"])
async def test_history_and_escalations_of_unknown_incident(
    client: AsyncClient, headers_for: Headers, path: str
) -> None:
    response = await client.get(
        f"{FEED}/{uuid.uuid4()}/{path}",
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )
    assert response.status_code == 404


# Acknowledging an escalation (proposed)


async def acknowledge(
    client: AsyncClient, incident_id: uuid.UUID, headers: dict[str, str]
) -> Any:
    return await client.post(
        f"{FEED}/{incident_id}/escalations/acknowledge", headers=headers
    )


async def ack_entries(session: AsyncSession) -> list[AuditEntry]:
    return list(
        await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == "incident.escalation_acknowledged")
            .order_by(AuditEntry.id)
        )
    )


async def test_head_of_security_acknowledges_an_escalation(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    incident = await make()
    db_session.add(Escalation(incident_id=incident.id, level=1, raised_at=T0))
    await db_session.flush()
    headers = await headers_for(Role.HEAD_OF_SECURITY)
    head = (
        await db_session.scalars(select(User).where(User.role == Role.HEAD_OF_SECURITY))
    ).one()

    response = await acknowledge(client, incident.id, headers)

    assert response.status_code == 200, response.text
    (escalation,) = response.json()
    assert escalation["level"] == 1
    assert escalation["acknowledged_by"] == str(head.id)
    assert escalation["acknowledged_at"] is not None
    # The list shows it too, and the status did not change.
    listed = await client.get(f"{FEED}/{incident.id}/escalations", headers=headers)
    assert listed.json() == [escalation]
    card = await client.get(f"{FEED}/{incident.id}", headers=headers)
    assert card.json()["status"] == "NEW"
    (entry,) = await ack_entries(db_session)
    assert (entry.actor_id, entry.result) == (head.id, AuditResult.SUCCESS)

    # Again: the same answer; the call is audited, with no levels.
    again = await acknowledge(client, incident.id, headers)
    assert again.status_code == 200
    assert again.json() == [escalation]
    assert [e.access_context["levels"] for e in await ack_entries(db_session)] == [
        [1],
        [],
    ]


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.ADMINISTRATOR])
async def test_other_roles_may_not_acknowledge(
    client: AsyncClient,
    db_session: AsyncSession,
    headers_for: Headers,
    make: Make,
    role: Role,
) -> None:
    incident = await make()
    db_session.add(Escalation(incident_id=incident.id, level=1, raised_at=T0))
    await db_session.flush()

    response = await acknowledge(client, incident.id, await headers_for(role))

    assert response.status_code == 403
    # The denied attempt is recorded by the permission check (BE-FR-72).
    denied = await db_session.scalar(
        select(AuditEntry).where(AuditEntry.action == "auth.denied")
    )
    assert denied is not None
    assert denied.result is AuditResult.DENIED
    # The refusal rolls back the request's session, which here also holds
    # the test's rows; "nothing changed" is checked in the service tests.
    assert await ack_entries(db_session) == []


async def test_acknowledging_without_an_escalation_is_409(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers, make: Make
) -> None:
    incident = await make()

    response = await acknowledge(
        client, incident.id, await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "NO_ESCALATION"
    # As every 409 of an incident action (§8.1).
    assert error["details"] == {"current_status": "NEW"}
    (entry,) = await ack_entries(db_session)
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "NO_ESCALATION")


async def test_acknowledging_an_unknown_incident_is_404(
    client: AsyncClient, db_session: AsyncSession, headers_for: Headers
) -> None:
    unknown = uuid.uuid4()

    response = await acknowledge(
        client, unknown, await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
    (entry,) = await ack_entries(db_session)
    assert (entry.result, entry.object_id) == (AuditResult.DENIED, str(unknown))


async def test_seeing_escalations_does_not_allow_acknowledging(
    client: AsyncClient,
    db_session: AsyncSession,
    headers_for: Headers,
    make: Make,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incident = await make()
    db_session.add(Escalation(incident_id=incident.id, level=1, raised_at=T0))
    await db_session.flush()
    headers = await headers_for(Role.HEAD_OF_SECURITY)
    monkeypatch.setitem(
        ROLE_PERMISSIONS,
        Role.HEAD_OF_SECURITY,
        frozenset({Permission.INCIDENTS_VIEW, Permission.ESCALATIONS_VIEW}),
    )

    assert (
        await client.get(f"{FEED}/{incident.id}/escalations", headers=headers)
    ).status_code == 200
    assert (await acknowledge(client, incident.id, headers)).status_code == 403
    # Refused by the endpoint's own check, which names the permission.
    denied = await db_session.scalar(
        select(AuditEntry).where(AuditEntry.action == "auth.denied")
    )
    assert denied is not None
    assert denied.access_context["permission"] == "escalations.acknowledge"


async def test_acknowledging_needs_a_login(client: AsyncClient) -> None:
    response = await client.post(f"{FEED}/{uuid.uuid4()}/escalations/acknowledge")

    assert response.status_code == 401
