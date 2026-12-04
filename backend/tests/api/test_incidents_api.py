"""The incident feed, card, history and escalations over HTTP (SRS §8.4)."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import (
    AuditEntry,
    Camera,
    Escalation,
    Incident,
    Participant,
    User,
)
from app.db.session import get_session
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import IncidentStatus, IncidentType, Role, severity_for
from app.main import create_app

T0 = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
PASSWORD = "correct-horse-battery"
FEED = "/api/v1/incidents"
# A stream address with a password: it must never reach a response.
SECRET_SOURCE = "rtsp://admin:camera-secret-42@10.0.0.5/stream"


@pytest.fixture
async def client(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    app = create_app()

    # The test's own session: everything is rolled back after the test.
    # (A 403 rolls the request's session back too, so a test checking one
    # makes it its last request.)
    async def test_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = test_session
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


Headers = Callable[[Role], Awaitable[dict[str, str]]]


@pytest.fixture
def headers_for(db_session: AsyncSession, migrated_db: Settings) -> Headers:
    """Logs in a new user with this role; gives the Authorization header."""

    async def make(role: Role) -> dict[str, str]:
        login_name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        db_session.add(
            User(login=login_name, password_hash=hash_password(PASSWORD), role=role)
        )
        await db_session.flush()
        new = await login(
            db_session,
            login_name,
            PASSWORD,
            policy=LoginPolicy.from_settings(migrated_db),
            now=datetime.now(UTC),
        )
        return {"Authorization": f"Bearer {new.token}"}

    return make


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


@pytest.mark.parametrize(
    "params",
    [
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
        {"level": 1, "raised_at": "2026-12-01T09:00:00Z", "acknowledged_at": None}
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
