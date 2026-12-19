"""Operator actions over HTTP (SRS §8.5), with real connections.

Real, committed rows (removed after), so that what the app does with its
own sessions is what is tested: a refused action's entry must be saved
although the request fails, and two clicks at the same moment must really
run in parallel.
"""

import asyncio
import re
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient, Response
from sqlalchemy import event as sa_event
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import (
    AuditEntry,
    Camera,
    Escalation,
    Incident,
    Notification,
    Timer,
    User,
)
from app.db.session import build_engine, create_session_factory
from app.domain.audit import AuditResult
from app.domain.camera import CameraSourceType
from app.domain.incident import (
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
    TimerKind,
    TimerState,
)
from app.main import create_app
from app.services import incident_actions

PASSWORD = "correct-horse-battery"
NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
Sessions = async_sessionmaker[AsyncSession]


@pytest.fixture
async def sessions(migrated_db: Settings) -> AsyncIterator[Sessions]:
    engine = build_engine(migrated_db)
    try:
        yield create_session_factory(engine)
    finally:
        await engine.dispose()
        # As the owner: the app may not delete audit entries (BE-FR-75).
        owner = create_async_engine(migrated_db.migration_database_url)
        try:
            async with owner.begin() as connection:
                await connection.execute(
                    text("TRUNCATE cameras, users, audit_entries CASCADE")
                )
        finally:
            await owner.dispose()


@pytest.fixture
async def client(sessions: Sessions) -> AsyncIterator[AsyncClient]:
    app = create_app()
    app.state.session_factory = sessions  # what the app's startup does
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


Headers = Callable[[Role], Awaitable[dict[str, str]]]


@pytest.fixture
def headers_for(sessions: Sessions, migrated_db: Settings) -> Headers:
    async def make(role: Role) -> dict[str, str]:
        name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        async with sessions() as session:
            session.add(
                User(login=name, password_hash=hash_password(PASSWORD), role=role)
            )
            await session.flush()
            new = await login(
                session,
                name,
                PASSWORD,
                policy=LoginPolicy.from_settings(migrated_db),
                now=datetime.now(UTC),
            )
            await session.commit()
        return {"Authorization": f"Bearer {new.token}"}

    return make


Make = Callable[[IncidentStatus], Awaitable[uuid.UUID]]


@pytest.fixture
def make(sessions: Sessions) -> Make:
    """A committed fall in this status; a NEW one has its escalation timer."""

    async def create(status: IncidentStatus) -> uuid.UUID:
        async with sessions() as session:
            camera = Camera(
                code=f"cam-{uuid.uuid4().hex[:6]}",
                name="Camera",
                source_type=CameraSourceType.RTSP,
                source_ref="rtsp://media-server/cam",
            )
            session.add(camera)
            await session.flush()
            incident = Incident(
                incident_type=IncidentType.FALL,
                severity=Severity.HIGH,
                status=status,
                camera_id=camera.id,
                occurred_at=NOW,
                created_received_at=NOW,
                model_version="test-model-1",
            )
            session.add(incident)
            await session.flush()
            if status is IncidentStatus.NEW:
                session.add(
                    Timer(
                        incident_id=incident.id,
                        kind=TimerKind.ESCALATION,
                        deadline_at=NOW,
                    )
                )
            await session.commit()
            return incident.id

    return create


async def post(
    client: AsyncClient,
    incident_id: uuid.UUID,
    action: str,
    headers: dict[str, str],
    **body: Any,
) -> Response:
    return await client.post(
        f"/api/v1/incidents/{incident_id}/{action}", json=body, headers=headers
    )


async def stored(sessions: Sessions, incident_id: uuid.UUID) -> Incident:
    async with sessions() as session:
        return await session.get_one(Incident, incident_id)


async def entries(sessions: Sessions, result: AuditResult) -> list[AuditEntry]:
    async with sessions() as session:
        statement = select(AuditEntry).where(
            AuditEntry.action == "incident.transition", AuditEntry.result == result
        )
        return list(await session.scalars(statement))


# The whole way, as an operator and the Head of Security would


async def test_from_new_to_closed(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    incident_id = await make(IncidentStatus.NEW)
    operator = await headers_for(Role.OPERATOR)
    head = await headers_for(Role.HEAD_OF_SECURITY)

    taken = await post(client, incident_id, "take", operator, expected_status="NEW")
    assert taken.status_code == 200
    assert taken.json()["status"] == "IN_PROGRESS"
    # The answer is the card: the new buttons come with it.
    assert taken.json()["allowed_actions"] == ["confirm", "reject"]
    assert taken.json()["timers"] == []  # the escalation was stopped

    confirmed = await post(
        client,
        incident_id,
        "confirm",
        operator,
        expected_status="IN_PROGRESS",
        note="Seen on camera.",
    )
    assert confirmed.json()["status"] == "CONFIRMED"
    assert confirmed.json()["decision_note"] == "Seen on camera."

    closed = await post(
        client,
        incident_id,
        "close",
        head,
        expected_status="CONFIRMED",
        measures="Guards sent, first aid given.",
    )
    assert closed.status_code == 200
    assert closed.json()["status"] == "CLOSED"
    assert closed.json()["measures"] == "Guards sent, first aid given."

    history = await client.get(f"/api/v1/incidents/{incident_id}/history", headers=head)
    assert [entry["to_status"] for entry in history.json()] == [
        "IN_PROGRESS",
        "CONFIRMED",
        "CLOSED",
    ]


@pytest.mark.acceptance("T-TMR-02")
async def test_take_cancels_the_escalation_timer(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    incident_id = await make(IncidentStatus.NEW)

    await post(
        client,
        incident_id,
        "take",
        await headers_for(Role.OPERATOR),
        expected_status="NEW",
    )

    async with sessions() as session:
        (timer,) = await session.scalars(select(Timer))
    assert timer.state is TimerState.CANCELLED


async def test_reject_keeps_the_reason(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    incident_id = await make(IncidentStatus.IN_PROGRESS)

    response = await post(
        client,
        incident_id,
        "reject",
        await headers_for(Role.OPERATOR),
        expected_status="IN_PROGRESS",
        reason="A cat, not a person.",
    )

    assert response.json()["status"] == "FALSE_ALARM"
    assert response.json()["decision_note"] == "A cat, not a person."


# Refused: the answer, nothing changed, and the attempt in the audit


@pytest.mark.parametrize(
    ("status", "action", "role", "body", "code", "http"),
    [
        pytest.param(
            IncidentStatus.IN_PROGRESS,
            "take",
            Role.OPERATOR,
            {"expected_status": "NEW"},
            "STATUS_CHANGED",
            409,
            id="someone was faster",
        ),
        pytest.param(
            IncidentStatus.NEW,
            "confirm",
            Role.OPERATOR,
            {"expected_status": "NEW"},
            "INVALID_TRANSITION",
            409,
            id="confirm before take",
        ),
        pytest.param(
            IncidentStatus.CONFIRMED,
            "close",
            Role.HEAD_OF_SECURITY,
            {"expected_status": "CONFIRMED"},
            "MEASURES_REQUIRED",
            400,
            id="close without measures",
        ),
        pytest.param(
            IncidentStatus.CONFIRMED,
            "close",
            Role.HEAD_OF_SECURITY,
            {"expected_status": "CONFIRMED", "measures": "   "},
            "MEASURES_REQUIRED",
            400,
            id="close with blank measures",
        ),
        pytest.param(
            IncidentStatus.IN_PROGRESS,
            "reject",
            Role.OPERATOR,
            {"expected_status": "IN_PROGRESS"},
            "REASON_REQUIRED",
            400,
            id="reject without reason",
        ),
    ],
)
@pytest.mark.acceptance("T-INC-04")
async def test_refused_action_is_answered_audited_and_changes_nothing(
    client: AsyncClient,
    sessions: Sessions,
    headers_for: Headers,
    make: Make,
    status: IncidentStatus,
    action: str,
    role: Role,
    body: dict[str, str],
    code: str,
    http: int,
) -> None:
    incident_id = await make(status)

    response = await post(client, incident_id, action, await headers_for(role), **body)

    assert response.status_code == http
    error = response.json()["error"]
    assert error["code"] == code
    # The client learns the real status, to reload its screen.
    assert error["details"] == {"current_status": status.value}
    assert (await stored(sessions, incident_id)).status is status
    # Saved although the request failed (BE-FR-18).
    (entry,) = await entries(sessions, AuditResult.FAILED)
    assert entry.reason == code
    assert entry.object_id == str(incident_id)
    assert await entries(sessions, AuditResult.SUCCESS) == []


@pytest.mark.acceptance("T-AU-03")
async def test_a_failing_audit_insert_undoes_the_status_change(
    sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    # BE-FR-14: the status update has already gone to the database when the
    # audit insert fails; both are rolled back, none is seen.
    incident_id = await make(IncidentStatus.NEW)
    headers = await headers_for(Role.OPERATOR)
    engine = sessions.kw["bind"].sync_engine
    statements: list[str] = []

    def failing_audit(*args: Any) -> None:
        statement = str(args[2])
        written = re.match(r"(INSERT INTO|UPDATE) (\w+)", statement)
        if written:
            statements.append(f"{written[1].split()[0]} {written[2]}")
        if statement.startswith("INSERT INTO audit_entries"):
            raise RuntimeError("audit insert failed")

    app = create_app()
    app.state.session_factory = sessions
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    sa_event.listen(engine, "before_cursor_execute", failing_audit)
    try:
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await post(
                client, incident_id, "take", headers, expected_status="NEW"
            )
    finally:
        sa_event.remove(engine, "before_cursor_execute", failing_audit)

    assert response.status_code == 500
    assert statements.index("UPDATE incidents") < statements.index(
        "INSERT audit_entries"
    )
    assert (await stored(sessions, incident_id)).status is IncidentStatus.NEW
    assert await entries(sessions, AuditResult.SUCCESS) == []
    async with sessions() as session:
        (timer,) = await session.scalars(select(Timer))
    assert timer.state is TimerState.PENDING


async def test_unknown_incident_is_not_found_and_audited(
    client: AsyncClient, sessions: Sessions, headers_for: Headers
) -> None:
    missing = uuid.uuid4()

    response = await post(
        client, missing, "take", await headers_for(Role.OPERATOR), expected_status="NEW"
    )

    assert response.status_code == 404
    assert response.json()["error"]["details"] == {}
    # A denied-access entry, not a failed rule (SRS §5.5).
    (entry,) = await entries(sessions, AuditResult.DENIED)
    assert (entry.reason, entry.object_id) == ("NOT_FOUND", str(missing))


@pytest.mark.parametrize(
    ("action", "role"),
    [
        pytest.param("take", Role.HEAD_OF_SECURITY, id="HOS may not take"),
        pytest.param("close", Role.OPERATOR, id="operator may not close"),
        pytest.param("take", Role.ADMINISTRATOR, id="admin may do nothing"),
    ],
)
@pytest.mark.acceptance("T-AC-04")
async def test_wrong_role_is_forbidden(
    client: AsyncClient,
    sessions: Sessions,
    headers_for: Headers,
    make: Make,
    action: str,
    role: Role,
) -> None:
    incident_id = await make(IncidentStatus.NEW)

    response = await post(
        client,
        incident_id,
        action,
        await headers_for(role),
        expected_status="NEW",
        measures="x",
    )

    assert response.status_code == 403
    assert (await stored(sessions, incident_id)).status is IncidentStatus.NEW


@pytest.mark.parametrize(
    ("status", "action", "role", "field"),
    [
        (IncidentStatus.IN_PROGRESS, "confirm", Role.OPERATOR, "note"),
        (IncidentStatus.IN_PROGRESS, "reject", Role.OPERATOR, "reason"),
        (IncidentStatus.CONFIRMED, "close", Role.HEAD_OF_SECURITY, "measures"),
    ],
)
async def test_text_with_u0000_is_a_validation_error(
    client: AsyncClient,
    sessions: Sessions,
    headers_for: Headers,
    make: Make,
    status: IncidentStatus,
    action: str,
    role: Role,
    field: str,
) -> None:
    # Postgres cannot store it: without the check this was a 500 with no
    # audit entry.
    incident_id = await make(status)

    response = await post(
        client,
        incident_id,
        action,
        await headers_for(role),
        expected_status=status.value,
        **{field: "a cat\u0000"},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert (await stored(sessions, incident_id)).status is status


@pytest.mark.parametrize(
    ("status", "action", "body"),
    [
        pytest.param(
            IncidentStatus.IN_PROGRESS,
            "confirm",
            {"expected_status": "IN_PROGRESS", "reason": "Seen on camera."},
            id="reason sent to confirm",
        ),
        pytest.param(
            IncidentStatus.NEW,
            "take",
            {"expected_status": "NEW", "status": "CLOSED"},
            id="unknown field",
        ),
    ],
)
async def test_unknown_field_is_refused_not_dropped(
    client: AsyncClient,
    sessions: Sessions,
    headers_for: Headers,
    make: Make,
    status: IncidentStatus,
    action: str,
    body: dict[str, str],
) -> None:
    # Dropping it silently would lose the operator's words with a 200.
    incident_id = await make(status)

    response = await post(
        client, incident_id, action, await headers_for(Role.OPERATOR), **body
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"
    assert (await stored(sessions, incident_id)).status is status


async def test_too_long_text_is_a_validation_error(
    client: AsyncClient, headers_for: Headers, make: Make
) -> None:
    incident_id = await make(IncidentStatus.CONFIRMED)

    response = await post(
        client,
        incident_id,
        "close",
        await headers_for(Role.HEAD_OF_SECURITY),
        expected_status="CONFIRMED",
        measures="x" * 4001,
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


# Two operators click "Take" at the same moment


async def test_two_takes_at_once_exactly_one_wins(
    client: AsyncClient,
    sessions: Sessions,
    headers_for: Headers,
    make: Make,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incident_id = await make(IncidentStatus.NEW)
    first, second = await headers_for(Role.OPERATOR), await headers_for(Role.OPERATOR)

    # Each take pauses after it has read the incident, so both are surely
    # inside at the same moment: without the row lock, both would read NEW.
    stop_escalation = incident_actions._stop_escalation

    async def slow_stop(session: AsyncSession, incident: uuid.UUID) -> None:
        await asyncio.sleep(0.3)
        await stop_escalation(session, incident)

    monkeypatch.setattr(incident_actions, "_stop_escalation", slow_stop)

    responses = await asyncio.gather(
        post(client, incident_id, "take", first, expected_status="NEW"),
        post(client, incident_id, "take", second, expected_status="NEW"),
    )

    assert sorted(response.status_code for response in responses) == [200, 409]
    loser = next(response for response in responses if response.status_code == 409)
    assert loser.json()["error"]["code"] == "STATUS_CHANGED"
    assert len(await entries(sessions, AuditResult.SUCCESS)) == 1
    async with sessions() as session:
        taken = await session.scalar(
            select(func.count())
            .select_from(Incident)
            .where(Incident.status == IncidentStatus.IN_PROGRESS)
        )
    assert taken == 1


# Acknowledging an escalation: saved for real, and refusals change nothing


ACKNOWLEDGED = "incident.escalation_acknowledged"


async def escalated(make: Make, sessions: Sessions) -> uuid.UUID:
    incident_id = await make(IncidentStatus.NEW)
    async with sessions() as session:
        session.add(Escalation(incident_id=incident_id, level=1, raised_at=NOW))
        await session.commit()
    return incident_id


async def stored_escalation(sessions: Sessions, incident_id: uuid.UUID) -> Escalation:
    async with sessions() as session:
        found = await session.scalar(
            select(Escalation).where(Escalation.incident_id == incident_id)
        )
        assert found is not None
        return found


async def ack_entries(sessions: Sessions) -> list[AuditEntry]:
    async with sessions() as session:
        statement = select(AuditEntry).where(AuditEntry.action == ACKNOWLEDGED)
        return list(await session.scalars(statement))


async def test_acknowledgement_is_saved(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    incident_id = await escalated(make, sessions)

    response = await post(
        client,
        incident_id,
        "escalations/acknowledge",
        await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 200
    escalation = await stored_escalation(sessions, incident_id)
    assert str(escalation.acknowledged_by) == response.json()[0]["acknowledged_by"]
    assert escalation.acknowledged_at is not None
    assert [e.result for e in await ack_entries(sessions)] == [AuditResult.SUCCESS]
    async with sessions() as session:
        refs = await session.scalars(
            select(Notification.payload_ref).where(
                Notification.incident_id == incident_id
            )
        )
        assert list(refs) == ["escalation.acknowledged"]


async def test_two_heads_at_once_one_acknowledgement(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    incident_id = await escalated(make, sessions)
    first, second = (
        await headers_for(Role.HEAD_OF_SECURITY),
        await headers_for(Role.HEAD_OF_SECURITY),
    )

    responses = await asyncio.gather(
        post(client, incident_id, "escalations/acknowledge", first),
        post(client, incident_id, "escalations/acknowledge", second),
    )

    # Both are told the same: whoever came first. Both calls are audited,
    # but only one acknowledged anything.
    assert [r.status_code for r in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    levels = sorted(e.access_context["levels"] for e in await ack_entries(sessions))
    assert levels == [[], [1]]


async def test_refused_acknowledgement_changes_nothing(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    incident_id = await escalated(make, sessions)

    response = await post(
        client, incident_id, "escalations/acknowledge", await headers_for(Role.OPERATOR)
    )

    assert response.status_code == 403
    escalation = await stored_escalation(sessions, incident_id)
    assert (escalation.acknowledged_by, escalation.acknowledged_at) == (None, None)


async def test_failed_acknowledgement_is_recorded(
    client: AsyncClient, sessions: Sessions, headers_for: Headers, make: Make
) -> None:
    # Saved although the request fails.
    incident_id = await make(IncidentStatus.NEW)

    response = await post(
        client,
        incident_id,
        "escalations/acknowledge",
        await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 409
    (entry,) = await ack_entries(sessions)
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "NO_ESCALATION")
