"""Identification results and decisions over HTTP (SRS §8.7, §10 rows 12-16)."""

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import (
    AuditEntry,
    Camera,
    Consent,
    Identification,
    Incident,
    Notification,
    Participant,
    Person,
    User,
)
from app.domain.audit import AuditResult
from app.domain.camera import CameraSourceType
from app.domain.identification import IdentificationStatus
from app.domain.incident import IncidentStatus, IncidentType, Role, Severity
from app.domain.notification import NotificationKind

Headers = Callable[[Role], Awaitable[dict[str, str]]]
Sessions = async_sessionmaker[AsyncSession]
NOW = datetime.now(UTC)


@dataclass(frozen=True)
class Setup:
    incident_id: uuid.UUID
    participant_id: uuid.UUID
    identification_id: uuid.UUID
    person_id: uuid.UUID
    consent_id: uuid.UUID

    @property
    def url(self) -> str:
        return (
            f"/api/v1/incidents/{self.incident_id}"
            f"/participants/{self.participant_id}/identification"
        )

    def decision(self, verb: str) -> str:
        return f"/api/v1/identifications/{self.identification_id}/{verb}"


async def build(
    session: AsyncSession,
    *,
    status: IdentificationStatus = IdentificationStatus.CANDIDATE_PRESENTED,
    incident_status: IncidentStatus = IncidentStatus.NEW,
    code: str = "cam-01",
) -> Setup:
    """An incident with one participant whose search found a candidate."""
    admin = User(
        login=f"adm-{uuid.uuid4().hex[:6]}", password_hash="x", role=Role.ADMINISTRATOR
    )
    camera = Camera(
        code=code,
        name="Camera",
        source_type=CameraSourceType.RTSP,
        source_ref=f"rtsp://media-server/{code}",
    )
    session.add_all([admin, camera])
    await session.flush()
    incident = Incident(
        incident_type=IncidentType.FALL,
        severity=Severity.HIGH,
        status=incident_status,
        camera_id=camera.id,
        occurred_at=NOW,
        created_received_at=NOW,
        model_version="fall-1.0",
    )
    consent = Consent(
        basis="Written consent",
        granted_at=NOW - timedelta(days=1),
        scope=["identification"],
        expires_at=NOW + timedelta(days=300),
        confirmation_ref="HR-1",
    )
    session.add_all([incident, consent])
    await session.flush()
    person = Person(
        display_label="Ivan P.",
        created_by=admin.id,
        active_consent_id=consent.id,
        search_enabled=True,
    )
    participant = Participant(
        incident_id=incident.id,
        run_id="run-1",
        track_id=7,
        confidence=0.9,
        model_version="fall-1.0",
        snapshot_ref="snapshots/secret-crop.jpg",
    )
    session.add_all([person, participant])
    await session.flush()
    consent.person_id = person.id
    values: dict[str, Any] = {"status": status}
    if status in (
        IdentificationStatus.CANDIDATE_PRESENTED,
        IdentificationStatus.CONFIRMED,
        IdentificationStatus.REJECTED,
    ):
        values |= {"candidate_person_id": person.id, "score": 0.72}
    if status in (IdentificationStatus.CONFIRMED, IdentificationStatus.REJECTED):
        values |= {"decided_by": admin.id, "decided_at": NOW}
    if status is IdentificationStatus.AMBIGUOUS:
        values["close_matches"] = 2
    if status not in (
        IdentificationStatus.PENDING,
        IdentificationStatus.NO_USABLE_FACE,
        IdentificationStatus.MODEL_VERSION_MISMATCH,
        IdentificationStatus.DATABASE_UNAVAILABLE,
    ):
        values["model_version"] = "insightface-buffalo_l-1.0"
    if status is IdentificationStatus.DATABASE_UNAVAILABLE:
        values |= {"attempts": 1, "next_attempt_at": NOW + timedelta(seconds=20)}
    identification = Identification(
        incident_id=incident.id, participant_id=participant.id, **values
    )
    session.add(identification)
    await session.flush()
    return Setup(
        incident_id=incident.id,
        participant_id=participant.id,
        identification_id=identification.id,
        person_id=person.id,
        consent_id=consent.id,
    )


async def build_live(sessions: Sessions, **changes: Any) -> Setup:
    async with sessions() as session:
        setup = await build(session, **changes)
        await session.commit()
        return setup


async def withdraw(session: AsyncSession, setup: Setup) -> None:
    # Revoked, and the sweep has run: no longer searchable.
    await session.execute(
        update(Consent)
        .where(Consent.id == setup.consent_id)
        .values(status="revoked", revoked_at=NOW)
    )
    await session.execute(
        update(Person)
        .where(Person.id == setup.person_id)
        .values(search_enabled=False, active_consent_id=None)
    )


async def entries(session: AsyncSession, action: str) -> list[AuditEntry]:
    return list(
        await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == action)
            .order_by(AuditEntry.id)
        )
    )


async def live_entries(sessions: Sessions, action: str) -> list[AuditEntry]:
    async with sessions() as session:
        return await entries(session, action)


# Reading a result (§10 row 12)


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_presented_candidate_is_shown_and_the_view_audited(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers, role: Role
) -> None:
    setup = await build(db_session)
    headers = await headers_for(role)

    response = await client.get(setup.url, headers=headers)

    assert response.status_code == 200
    assert response.json() == {
        "id": str(setup.identification_id),
        "incident_id": str(setup.incident_id),
        "participant_id": str(setup.participant_id),
        "status": "candidate_presented",
        "search_running": False,
        "candidate": {
            "person_id": str(setup.person_id),
            "display_label": "Ivan P.",
            "score": 0.72,
            "withdrawn": False,
        },
        "close_matches": None,
        "decided_by": None,
        "decided_at": None,
        "version": 1,
    }
    # No face data or snapshot reference, ever.
    assert "snapshot" not in response.text
    [entry] = await entries(db_session, "identification.view")
    assert (entry.result, entry.actor_role, entry.object_id) == (
        AuditResult.SUCCESS,
        role,
        str(setup.identification_id),
    )
    assert entry.access_context["participant_id"] == str(setup.participant_id)
    assert entry.access_context["status"] == "candidate_presented"


@pytest.mark.acceptance("T-AU-01")
async def test_every_read_is_audited(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session)
    headers = await headers_for(Role.OPERATOR)

    for _ in range(2):
        await client.get(setup.url, headers=headers)

    assert len(await entries(db_session, "identification.view")) == 2


@pytest.mark.parametrize(
    ("status", "candidate", "close_matches", "running"),
    [
        (IdentificationStatus.PENDING, False, None, False),
        (IdentificationStatus.NO_MATCH, False, None, False),
        (IdentificationStatus.AMBIGUOUS, False, 2, False),
        (IdentificationStatus.NO_USABLE_FACE, False, None, False),
        (IdentificationStatus.MODEL_VERSION_MISMATCH, False, None, False),
        # §11.7: 200 with the state, not a 5xx; a retry is coming.
        (IdentificationStatus.DATABASE_UNAVAILABLE, False, None, True),
    ],
)
async def test_other_states(
    db_session: AsyncSession,
    client: AsyncClient,
    headers_for: Headers,
    status: IdentificationStatus,
    candidate: bool,
    close_matches: int | None,
    running: bool,
) -> None:
    setup = await build(db_session, status=status)

    response = await client.get(setup.url, headers=await headers_for(Role.OPERATOR))

    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["candidate"], body["close_matches"]) == (
        status.value,
        None,
        close_matches,
    )
    assert body["search_running"] is running


async def test_withdrawn_candidate_is_not_named(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    # §11.8: the consent ended after the search.
    setup = await build(db_session)
    await withdraw(db_session, setup)

    response = await client.get(
        setup.url, headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    candidate = response.json()["candidate"]
    assert (candidate["display_label"], candidate["withdrawn"]) == (None, True)
    assert "Ivan" not in response.text


async def search_turned_off(session: AsyncSession, setup: Setup) -> None:
    # The consent is still valid; only searching is off.
    await session.execute(
        update(Person).where(Person.id == setup.person_id).values(search_enabled=False)
    )


async def consent_of_someone_else(session: AsyncSession, setup: Setup) -> None:
    # The pointer names a valid consent, but it is another person's.
    person = await session.get_one(Person, setup.person_id)
    other = Person(display_label="Other", created_by=person.created_by)
    session.add(other)
    await session.flush()
    await session.execute(
        update(Consent).where(Consent.id == setup.consent_id).values(person_id=other.id)
    )


@pytest.mark.parametrize("change", [search_turned_off, consent_of_someone_else])
@pytest.mark.acceptance("T-ID-04")
async def test_a_candidate_who_may_not_be_searched_is_withdrawn(
    db_session: AsyncSession,
    client: AsyncClient,
    headers_for: Headers,
    change: Callable[[AsyncSession, Setup], Awaitable[None]],
) -> None:
    setup = await build(db_session)
    await change(db_session, setup)

    response = await client.get(
        setup.url, headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.json()["candidate"]["withdrawn"] is True


async def test_a_consent_past_its_end_withdraws_before_the_sweep(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session)
    await db_session.execute(
        update(Consent)
        .where(Consent.id == setup.consent_id)
        .values(expires_at=NOW - timedelta(seconds=1), granted_at=NOW - timedelta(2))
    )

    response = await client.get(
        setup.url, headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.json()["candidate"]["withdrawn"] is True


@pytest.mark.parametrize(
    "status", [IdentificationStatus.CONFIRMED, IdentificationStatus.REJECTED]
)
async def test_decisions_are_shown_to_the_head_of_security_only(
    db_session: AsyncSession,
    client: AsyncClient,
    headers_for: Headers,
    status: IdentificationStatus,
) -> None:
    # §11.5, OQ-21: the Operator sees the state, not the decided identity.
    setup = await build(db_session, status=status)

    hos = (
        await client.get(setup.url, headers=await headers_for(Role.HEAD_OF_SECURITY))
    ).json()
    operator = (
        await client.get(setup.url, headers=await headers_for(Role.OPERATOR))
    ).json()

    assert hos["candidate"]["person_id"] == str(setup.person_id)
    assert hos["decided_by"] is not None
    assert hos["decided_at"] is not None
    assert operator["status"] == status.value
    assert (operator["candidate"], operator["decided_by"], operator["decided_at"]) == (
        None,
        None,
        None,
    )


async def test_no_identification_yet_is_not_found(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session)
    other = Participant(
        incident_id=setup.incident_id,
        run_id="run-1",
        track_id=8,
        confidence=0.9,
        model_version="fall-1.0",
    )
    db_session.add(other)
    await db_session.flush()

    response = await client.get(
        f"/api/v1/incidents/{setup.incident_id}/participants/{other.id}/identification",
        headers=await headers_for(Role.OPERATOR),
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"


@pytest.mark.parametrize("which", ["incident", "participant"])
async def test_unknown_ids_are_not_found(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers, which: str
) -> None:
    setup = await build(db_session)
    incident_id = uuid.uuid4() if which == "incident" else setup.incident_id
    participant_id = uuid.uuid4() if which == "participant" else setup.participant_id

    response = await client.get(
        f"/api/v1/incidents/{incident_id}/participants/{participant_id}/identification",
        headers=await headers_for(Role.OPERATOR),
    )

    assert response.status_code == 404


# Refused reads: audited as DENIED (BE-FR-71, BE-FR-72)


@pytest.mark.acceptance("T-AC-01")
async def test_administrator_gets_403_and_it_is_audited(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    # T-AC-01.
    setup = await build_live(live_sessions)

    response = await live_client.get(
        setup.url, headers=await live_headers_for(Role.ADMINISTRATOR)
    )

    assert response.status_code == 403
    assert "Ivan" not in response.text
    [entry] = await live_entries(live_sessions, "auth.denied")
    assert (entry.result, entry.actor_role) == (
        AuditResult.DENIED,
        Role.ADMINISTRATOR,
    )
    assert await live_entries(live_sessions, "identification.view") == []


@pytest.mark.parametrize(
    "incident_status",
    [
        IncidentStatus.SUSPECTED,
        IncidentStatus.NOT_CONFIRMED,
        IncidentStatus.FALSE_ALARM,
    ],
)
@pytest.mark.acceptance("T-ID-01")
async def test_an_incident_that_may_not_be_searched_is_refused(
    live_sessions: Sessions,
    live_client: AsyncClient,
    live_headers_for: Headers,
    incident_status: IncidentStatus,
) -> None:
    # P1, P2.
    setup = await build_live(live_sessions, incident_status=incident_status)

    response = await live_client.get(
        setup.url, headers=await live_headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDENTIFICATION_NOT_ALLOWED"
    assert "Ivan" not in response.text
    [entry] = await live_entries(live_sessions, "identification.view")
    assert (entry.result, entry.reason) == (
        AuditResult.DENIED,
        "IDENTIFICATION_NOT_ALLOWED",
    )


@pytest.mark.acceptance("T-ID-03")
async def test_a_participant_of_another_incident_is_refused(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    # P3.
    setup = await build_live(live_sessions)
    other = await build_live(live_sessions, code="cam-02")

    response = await live_client.get(
        f"/api/v1/incidents/{other.incident_id}"
        f"/participants/{setup.participant_id}/identification",
        headers=await live_headers_for(Role.OPERATOR),
    )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDENTIFICATION_NOT_ALLOWED"
    [entry] = await live_entries(live_sessions, "identification.view")
    assert entry.result is AuditResult.DENIED


# Deciding (§11.5, rows 14 and 15)


async def notifications(session: AsyncSession) -> list[tuple[str, str]]:
    rows = await session.execute(
        select(Notification.kind, Notification.target_role).order_by(
            Notification.target_role
        )
    )
    return [(kind.value, role.value) for kind, role in rows.all()]


@pytest.mark.parametrize(
    ("verb", "status"),
    [
        ("confirm", IdentificationStatus.CONFIRMED),
        ("reject", IdentificationStatus.REJECTED),
    ],
)
@pytest.mark.acceptance("T-ID-05")
async def test_head_of_security_decides(
    db_session: AsyncSession,
    client: AsyncClient,
    headers_for: Headers,
    verb: str,
    status: IdentificationStatus,
) -> None:
    setup = await build(db_session)
    headers = await headers_for(Role.HEAD_OF_SECURITY)

    response = await client.post(
        setup.decision(verb),
        json={"candidate_id": str(setup.person_id)},
        headers=headers,
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == status.value
    assert body["candidate"]["person_id"] == str(setup.person_id)
    assert body["decided_at"] is not None
    assert body["version"] == 2
    stored = await db_session.get_one(Identification, setup.identification_id)
    await db_session.refresh(stored)
    assert stored.status is status
    assert str(stored.decided_by) == body["decided_by"]
    [entry] = await entries(db_session, f"identification.{verb}")
    assert entry.result is AuditResult.SUCCESS
    assert entry.actor_role is Role.HEAD_OF_SECURITY
    # The same wrong candidate can be recognised in the audit.
    assert entry.access_context["candidate_id"] == str(setup.person_id)
    # A signal to the Operator and the Head of Security, never the Admin.
    assert await notifications(db_session) == [
        ("identification_update", "HEAD_OF_SECURITY"),
        ("identification_update", "OPERATOR"),
    ]


async def test_body_must_name_only_the_candidate(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session)

    response = await client.post(
        setup.decision("confirm"),
        json={"candidate_id": str(setup.person_id), "note": "x"},
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 400


@pytest.mark.parametrize("verb", ["confirm", "reject"])
@pytest.mark.parametrize("role", [Role.OPERATOR, Role.ADMINISTRATOR])
@pytest.mark.acceptance("T-AC-02")
async def test_only_the_head_of_security_decides(
    live_sessions: Sessions,
    live_client: AsyncClient,
    live_headers_for: Headers,
    verb: str,
    role: Role,
) -> None:
    # BE-FR-44, R-ID-5.
    setup = await build_live(live_sessions)

    response = await live_client.post(
        setup.decision(verb),
        json={"candidate_id": str(setup.person_id)},
        headers=await live_headers_for(role),
    )

    assert response.status_code == 403
    [entry] = await live_entries(live_sessions, "auth.denied")
    assert entry.actor_role is role
    async with live_sessions() as session:
        stored = await session.get_one(Identification, setup.identification_id)
    assert stored.status is IdentificationStatus.CANDIDATE_PRESENTED


async def refused_decision(
    sessions: Sessions,
    client: AsyncClient,
    headers: dict[str, str],
    setup: Setup,
    verb: str = "confirm",
    candidate_id: uuid.UUID | None = None,
) -> tuple[int, str, AuditEntry]:
    response = await client.post(
        setup.decision(verb),
        json={"candidate_id": str(candidate_id or setup.person_id)},
        headers=headers,
    )
    [entry] = await live_entries(sessions, f"identification.{verb}")
    return response.status_code, response.json()["error"]["code"], entry


async def test_another_candidate_than_the_one_shown_is_refused(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    setup = await build_live(live_sessions)
    headers = await live_headers_for(Role.HEAD_OF_SECURITY)

    status, code, entry = await refused_decision(
        live_sessions, live_client, headers, setup, candidate_id=uuid.uuid4()
    )

    assert (status, code) == (409, "CANDIDATE_CHANGED")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "CANDIDATE_CHANGED")


@pytest.mark.parametrize(
    "status",
    [
        IdentificationStatus.CONFIRMED,
        IdentificationStatus.REJECTED,
        IdentificationStatus.AMBIGUOUS,
        IdentificationStatus.NO_MATCH,
        IdentificationStatus.PENDING,
    ],
)
async def test_only_a_presented_candidate_is_decided(
    live_sessions: Sessions,
    live_client: AsyncClient,
    live_headers_for: Headers,
    status: IdentificationStatus,
) -> None:
    # BE-FR-41: an ambiguous result has nobody to confirm.
    setup = await build_live(live_sessions, status=status)
    headers = await live_headers_for(Role.HEAD_OF_SECURITY)

    result, code, entry = await refused_decision(
        live_sessions, live_client, headers, setup
    )

    assert (result, code) == (409, "INVALID_TRANSITION")
    assert entry.result is AuditResult.FAILED


async def test_a_withdrawn_candidate_cannot_be_confirmed_but_can_be_rejected(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    setup = await build_live(live_sessions)
    async with live_sessions() as session:
        await withdraw(session, setup)
        await session.commit()
    headers = await live_headers_for(Role.HEAD_OF_SECURITY)

    status, code, _ = await refused_decision(live_sessions, live_client, headers, setup)
    rejected = await live_client.post(
        setup.decision("reject"),
        json={"candidate_id": str(setup.person_id)},
        headers=headers,
    )

    assert (status, code) == (409, "CANDIDATE_WITHDRAWN")
    assert rejected.status_code == 200
    assert rejected.json()["candidate"]["display_label"] is None


async def test_no_decision_on_a_dismissed_incident(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    setup = await build_live(live_sessions, incident_status=IncidentStatus.FALSE_ALARM)
    headers = await live_headers_for(Role.HEAD_OF_SECURITY)

    status, code, entry = await refused_decision(
        live_sessions, live_client, headers, setup
    )

    assert (status, code) == (409, "IDENTIFICATION_NOT_ALLOWED")
    assert entry.result is AuditResult.DENIED


async def test_a_confirmation_waits_for_a_false_alarm_being_saved(
    live_sessions: Sessions, live_client: AsyncClient, live_headers_for: Headers
) -> None:
    # P2 under concurrency: the Operator's FALSE_ALARM is not committed yet.
    setup = await build_live(live_sessions)
    headers = await live_headers_for(Role.HEAD_OF_SECURITY)
    async with live_sessions() as operator:
        await operator.execute(
            update(Incident)
            .where(Incident.id == setup.incident_id)
            .values(status=IncidentStatus.FALSE_ALARM)
        )
        confirm = asyncio.create_task(
            live_client.post(
                setup.decision("confirm"),
                json={"candidate_id": str(setup.person_id)},
                headers=headers,
            )
        )
        await asyncio.sleep(0.3)
        # Waiting for the incident row, not deciding on the old status.
        assert not confirm.done()
        await operator.commit()

    response = await asyncio.wait_for(confirm, timeout=10)

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "IDENTIFICATION_NOT_ALLOWED"
    async with live_sessions() as session:
        stored = await session.get_one(Identification, setup.identification_id)
    assert stored.status is IdentificationStatus.CANDIDATE_PRESENTED


async def test_unknown_identification_is_not_found(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.post(
        f"/api/v1/identifications/{uuid.uuid4()}/confirm",
        json={"candidate_id": str(uuid.uuid4())},
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 404


# History (§10 row 16)


async def test_head_of_security_reads_the_history(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    # Any incident status: a false alarm's history stays readable.
    setup = await build(
        db_session,
        status=IdentificationStatus.REJECTED,
        incident_status=IncidentStatus.FALSE_ALARM,
    )

    response = await client.get(
        f"/api/v1/incidents/{setup.incident_id}/identifications",
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 200
    [item] = response.json()
    assert (item["id"], item["status"]) == (str(setup.identification_id), "rejected")
    assert item["candidate"]["person_id"] == str(setup.person_id)
    [entry] = await entries(db_session, "identification.history_view")
    assert entry.object_id is None
    assert entry.access_context["incident_id"] == str(setup.incident_id)
    assert entry.access_context["identification_ids"] == [str(setup.identification_id)]


async def test_history_of_an_unknown_incident_is_not_found(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(
        f"/api/v1/incidents/{uuid.uuid4()}/identifications",
        headers=await headers_for(Role.HEAD_OF_SECURITY),
    )

    assert response.status_code == 404


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.ADMINISTRATOR])
async def test_others_may_not_read_the_history(
    live_sessions: Sessions,
    live_client: AsyncClient,
    live_headers_for: Headers,
    role: Role,
) -> None:
    setup = await build_live(live_sessions)

    response = await live_client.get(
        f"/api/v1/incidents/{setup.incident_id}/identifications",
        headers=await live_headers_for(role),
    )

    assert response.status_code == 403
    assert len(await live_entries(live_sessions, "auth.denied")) == 1


# The card shows the state only


async def test_card_shows_the_identification_state_only(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session)

    response = await client.get(
        f"/api/v1/incidents/{setup.incident_id}",
        headers=await headers_for(Role.OPERATOR),
    )

    [participant] = response.json()["participants"]
    assert participant["identification_status"] == "candidate_presented"
    assert "Ivan" not in response.text
    assert str(setup.person_id) not in response.text
    # Not a read of the result: no identification entry.
    assert await entries(db_session, "identification.view") == []


async def test_card_of_a_dismissed_incident_shows_no_state(
    db_session: AsyncSession, client: AsyncClient, headers_for: Headers
) -> None:
    setup = await build(db_session, incident_status=IncidentStatus.FALSE_ALARM)

    response = await client.get(
        f"/api/v1/incidents/{setup.incident_id}",
        headers=await headers_for(Role.OPERATOR),
    )

    [participant] = response.json()["participants"]
    assert participant["identification_status"] is None


def test_notification_kind_exists() -> None:
    assert NotificationKind.IDENTIFICATION_UPDATE.value == "identification_update"
