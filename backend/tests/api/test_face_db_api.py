"""The Face DB and consents over HTTP (SRS §8.8, §10 rows 17-20).

Real, committed rows (removed after): a refused change rolls the request's
session back and must still save its audit entry.
"""

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient, Response
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.db.models import AuditEntry, Consent, FaceEmbedding, Person
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.face import EMBEDDING_DIM
from app.domain.incident import Role

Headers = Callable[[Role], Awaitable[dict[str, str]]]
Sessions = async_sessionmaker[AsyncSession]

PERSONS = "/api/v1/face-db/persons"
CONSENTS = "/api/v1/consents"
MODEL = "insightface-buffalo_l-1.0"
UNIT = [1.0] + [0.0] * (EMBEDDING_DIM - 1)
LABEL = "Ivan Petrov, security guard"
NOW = datetime.now(UTC)


def consent_body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "basis": "Written consent, employment contract annex 3",
        "granted_at": (NOW - timedelta(days=10)).isoformat(),
        "scope": ["identification"],
        "expires_at": (NOW + timedelta(days=365)).isoformat(),
        "confirmation_ref": "HR-2026-0042",
    }
    return body | changes


@pytest.fixture
async def admin(live_headers_for: Headers) -> dict[str, str]:
    return await live_headers_for(Role.ADMINISTRATOR)


async def new_consent(
    client: AsyncClient, headers: dict[str, str], **changes: Any
) -> dict[str, Any]:
    response = await client.post(
        CONSENTS, json=consent_body(**changes), headers=headers
    )
    assert response.status_code == 201, response.text
    consent: dict[str, Any] = response.json()
    return consent


async def new_person(
    client: AsyncClient, headers: dict[str, str]
) -> tuple[dict[str, Any], dict[str, Any]]:
    consent = await new_consent(client, headers)
    response = await client.post(
        PERSONS,
        json={"display_label": LABEL, "consent_id": consent["id"]},
        headers=headers,
    )
    assert response.status_code == 201, response.text
    return response.json(), consent


async def entries(sessions: Sessions, action: str) -> list[AuditEntry]:
    async with sessions() as session:
        statement = (
            select(AuditEntry)
            .where(AuditEntry.action == action)
            .order_by(AuditEntry.id)
        )
        return list(await session.scalars(statement))


async def count(sessions: Sessions, model: type[Any]) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(model)) or 0


def error_of(response: Response) -> dict[str, Any]:
    error: dict[str, Any] = response.json()["error"]
    return error


# Who may


ROUTES = [
    ("GET", PERSONS, None, "face_db.view"),
    (
        "POST",
        PERSONS,
        {"display_label": "X", "consent_id": str(uuid.uuid4())},
        "face_db.edit",
    ),
    (
        "PATCH",
        f"{PERSONS}/{uuid.uuid4()}",
        {"expected_version": 1, "display_label": "X"},
        "face_db.edit",
    ),
    (
        "DELETE",
        f"{PERSONS}/{uuid.uuid4()}?expected_version=1",
        None,
        "face_db.delete",
    ),
    (
        "POST",
        f"{PERSONS}/{uuid.uuid4()}/embeddings",
        {"vector": UNIT, "model_version": MODEL},
        "face_db.edit",
    ),
    ("GET", CONSENTS, None, "consents.manage"),
    ("POST", CONSENTS, consent_body(), "consents.manage"),
    (
        "PATCH",
        f"{CONSENTS}/{uuid.uuid4()}",
        {"expected_version": 1, "status": "revoked"},
        "consents.manage",
    ),
]


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
@pytest.mark.parametrize(("method", "url", "body", "permission"), ROUTES)
async def test_only_the_administrator(
    live_client: AsyncClient,
    live_headers_for: Headers,
    live_sessions: Sessions,
    role: Role,
    method: str,
    url: str,
    body: dict[str, Any] | None,
    permission: str,
) -> None:
    # SRS §10 rows 17-20: ADM only. Not even the Head of Security, who
    # confirms identifications, manages who can be identified.
    response = await live_client.request(
        method, url, json=body, headers=await live_headers_for(role)
    )

    assert response.status_code == 403
    # Each route checks its own row of §10 (view, edit, delete, consents).
    (denial,) = await entries(live_sessions, "auth.denied")
    assert denial.access_context["permission"] == permission


async def test_not_logged_in_is_401(live_client: AsyncClient) -> None:
    assert (await live_client.get(PERSONS)).status_code == 401


# The whole life of a record


async def test_enrol_identify_ready_revoke_remove(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    person, consent = await new_person(live_client, admin)
    assert consent["person_id"] is None  # read before the person existed
    assert person["display_label"] == LABEL
    assert person["search_enabled"] is True
    assert person["active_consent_id"] == consent["id"]
    assert person["embedding_count"] == 0
    assert person["status"] == "active"
    ends = datetime.fromisoformat(consent["expires_at"])
    assert datetime.fromisoformat(person["active_consent_expires_at"]) == ends

    added = await live_client.post(
        f"{PERSONS}/{person['id']}/embeddings",
        json={"vector": UNIT, "model_version": MODEL},
        headers=admin,
    )
    assert added.status_code == 201, added.text
    assert set(added.json()) == {"id", "person_id", "model_version", "created_at"}

    listed = await live_client.get(PERSONS, headers=admin)
    (shown,) = listed.json()["items"]
    assert shown["embedding_count"] == 1
    assert shown["active_consent_expires_at"] is not None
    assert "vector" not in listed.text

    relabeled = await live_client.patch(
        f"{PERSONS}/{person['id']}",
        json={"expected_version": shown["version"], "display_label": " Ivan P. "},
        headers=admin,
    )
    assert relabeled.status_code == 200, relabeled.text
    assert relabeled.json()["display_label"] == "Ivan P."
    assert relabeled.json()["embedding_count"] == 1
    assert datetime.fromisoformat(relabeled.json()["active_consent_expires_at"]) == ends

    (linked,) = (await live_client.get(CONSENTS, headers=admin)).json()["items"]
    revoked = await live_client.patch(
        f"{CONSENTS}/{consent['id']}",
        json={"expected_version": linked["version"], "status": "revoked"},
        headers=admin,
    )
    assert revoked.status_code == 200, revoked.text
    assert revoked.json()["status"] == "revoked"
    assert revoked.json()["revoked_at"] is not None
    assert await count(live_sessions, FaceEmbedding) == 0

    (after,) = (await live_client.get(PERSONS, headers=admin)).json()["items"]
    assert (after["search_enabled"], after["active_consent_id"]) == (False, None)
    removed = await live_client.delete(
        f"{PERSONS}/{person['id']}",
        params={"expected_version": after["version"]},
        headers=admin,
    )
    assert removed.status_code == 204
    (tombstone,) = (await live_client.get(PERSONS, headers=admin)).json()["items"]
    assert tombstone["status"] == "removed"
    assert tombstone["display_label"] is None
    assert tombstone["removed_at"] is not None


async def test_consent_shows_everything_recorded(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    consent = await new_consent(live_client, admin, scope=[" identification ", "x"])

    assert set(consent) == {
        "id",
        "person_id",
        "basis",
        "granted_at",
        "scope",
        "expires_at",
        "status",
        "revoked_at",
        "confirmation_ref",
        "created_at",
        "version",
    }
    assert consent["scope"] == ["identification", "x"]
    assert (consent["status"], consent["revoked_at"]) == ("valid", None)


async def test_later_consent_for_a_person(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    person, _ = await new_person(live_client, admin)

    later = await new_consent(live_client, admin, person_id=person["id"])

    assert later["person_id"] == person["id"]


# Refusals: answered and audited, nothing saved


@pytest.mark.acceptance("T-CFG-02")
async def test_person_with_an_unknown_consent(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    consent_id = str(uuid.uuid4())

    response = await live_client.post(
        PERSONS, json={"display_label": LABEL, "consent_id": consent_id}, headers=admin
    )

    assert (response.status_code, error_of(response)["code"]) == (404, "NOT_FOUND")
    assert await count(live_sessions, Person) == 0
    (entry,) = await entries(live_sessions, "person.create")
    assert (entry.result, entry.reason, entry.object_id) == (
        AuditResult.DENIED,
        "NOT_FOUND",
        None,
    )
    assert entry.access_context["consent_id"] == consent_id


async def test_vector_of_another_model(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    person, _ = await new_person(live_client, admin)

    response = await live_client.post(
        f"{PERSONS}/{person['id']}/embeddings",
        json={"vector": UNIT, "model_version": "insightface-antelope-2"},
        headers=admin,
    )

    assert response.status_code == 409
    assert error_of(response)["code"] == "MODEL_VERSION_MISMATCH"
    assert await count(live_sessions, FaceEmbedding) == 0
    (entry,) = await entries(live_sessions, "face_embedding.create")
    assert (entry.result, entry.reason) == (
        AuditResult.FAILED,
        "MODEL_VERSION_MISMATCH",
    )
    assert (entry.object_type, entry.object_id) == (
        AuditObjectType.PERSON,
        person["id"],
    )


async def test_vector_of_the_wrong_length(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    person, _ = await new_person(live_client, admin)

    response = await live_client.post(
        f"{PERSONS}/{person['id']}/embeddings",
        json={"vector": UNIT[:128], "model_version": MODEL},
        headers=admin,
    )

    assert response.status_code == 400
    assert error_of(response)["code"] == "INVALID_EMBEDDING"
    (entry,) = await entries(live_sessions, "face_embedding.create")
    assert entry.reason == "INVALID_EMBEDDING"
    # The refused vector is not kept anywhere either.
    assert "1.0" not in repr(entry.access_context)


async def test_stale_version_gives_the_current_one(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    person, _ = await new_person(live_client, admin)

    response = await live_client.patch(
        f"{PERSONS}/{person['id']}",
        json={"expected_version": person["version"] - 1, "display_label": "X"},
        headers=admin,
    )

    assert response.status_code == 409
    assert error_of(response)["details"] == {"current_version": person["version"]}
    (shown,) = (await live_client.get(PERSONS, headers=admin)).json()["items"]
    assert shown["display_label"] == LABEL
    (entry,) = await entries(live_sessions, "person.update")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "VERSION_CHANGED")


async def test_consent_back_to_valid_is_refused(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    consent = await new_consent(live_client, admin)

    response = await live_client.patch(
        f"{CONSENTS}/{consent['id']}",
        json={"expected_version": consent["version"], "status": "valid"},
        headers=admin,
    )

    assert (response.status_code, error_of(response)["code"]) == (
        400,
        "STATUS_NOT_ALLOWED",
    )
    (entry,) = await entries(live_sessions, "consent.status")
    assert entry.access_context["status"] == "valid"


async def test_removing_twice(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    person, _ = await new_person(live_client, admin)
    url = f"{PERSONS}/{person['id']}"
    first = await live_client.delete(
        url, params={"expected_version": person["version"]}, headers=admin
    )
    (tombstone,) = (await live_client.get(PERSONS, headers=admin)).json()["items"]

    again = await live_client.delete(
        url, params={"expected_version": tombstone["version"]}, headers=admin
    )

    assert first.status_code == 204
    assert (again.status_code, error_of(again)["code"]) == (409, "PERSON_REMOVED")


async def test_consent_already_ended(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    response = await live_client.post(
        CONSENTS,
        json=consent_body(expires_at=(NOW - timedelta(days=1)).isoformat()),
        headers=admin,
    )

    assert (response.status_code, error_of(response)["code"]) == (
        400,
        "CONSENT_EXPIRED",
    )
    assert await count(live_sessions, Consent) == 0
    (entry,) = await entries(live_sessions, "consent.create")
    assert entry.result is AuditResult.FAILED


# Malformed requests


@pytest.mark.parametrize(
    ("url", "body"),
    [
        pytest.param(PERSONS, {"display_label": "   ", "consent_id": "x"}, id="blank"),
        pytest.param(
            PERSONS,
            {"display_label": "A", "consent_id": str(uuid.uuid4()), "x": 1},
            id="extra-field",
        ),
        pytest.param(CONSENTS, consent_body(scope=[]), id="empty-scope"),
        pytest.param(
            CONSENTS, consent_body(granted_at="2026-12-01T10:00:00"), id="naive-time"
        ),
        pytest.param(CONSENTS, consent_body(basis="a\x00b"), id="nul"),
        pytest.param(
            f"{PERSONS}/{uuid.uuid4()}/embeddings",
            {"vector": [True] * EMBEDDING_DIM, "model_version": MODEL},
            id="booleans",
        ),
        pytest.param(
            f"{PERSONS}/{uuid.uuid4()}/embeddings",
            {"vector": ["0.5"] * EMBEDDING_DIM, "model_version": MODEL},
            id="strings",
        ),
        pytest.param(
            f"{PERSONS}/{uuid.uuid4()}/embeddings",
            {"vector": [0.0] * 5000, "model_version": MODEL},
            id="huge",
        ),
    ],
)
async def test_malformed_body(
    live_client: AsyncClient, admin: dict[str, str], url: str, body: dict[str, Any]
) -> None:
    response = await live_client.post(url, json=body, headers=admin)

    assert (response.status_code, error_of(response)["code"]) == (
        400,
        "VALIDATION_ERROR",
    )


async def test_delete_needs_the_version(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    response = await live_client.delete(f"{PERSONS}/{uuid.uuid4()}", headers=admin)

    assert response.status_code == 400


# Lists


async def test_persons_page_by_page(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    made = [(await new_person(live_client, admin))[0]["id"] for _ in range(3)]

    first = (await live_client.get(PERSONS, params={"limit": 2}, headers=admin)).json()
    second = (
        await live_client.get(
            PERSONS, params={"limit": 2, "cursor": first["next_cursor"]}, headers=admin
        )
    ).json()

    assert (len(first["items"]), len(second["items"])) == (2, 1)
    shown = [item["id"] for item in first["items"] + second["items"]]
    assert shown == list(reversed(made))  # newest first, none twice
    assert second["next_cursor"] is None


async def test_consents_filtered(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    person, linked = await new_person(live_client, admin)
    unlinked = await new_consent(live_client, admin)
    await live_client.patch(
        f"{CONSENTS}/{unlinked['id']}",
        json={"expected_version": unlinked["version"], "status": "revoked"},
        headers=admin,
    )

    of_person = await live_client.get(
        CONSENTS, params={"person_id": person["id"]}, headers=admin
    )
    revoked = await live_client.get(
        CONSENTS, params={"status": "revoked"}, headers=admin
    )

    assert [c["id"] for c in of_person.json()["items"]] == [linked["id"]]
    assert [c["id"] for c in revoked.json()["items"]] == [unlinked["id"]]


async def test_persons_filtered_by_status(
    live_client: AsyncClient, admin: dict[str, str]
) -> None:
    kept, _ = await new_person(live_client, admin)
    gone, _ = await new_person(live_client, admin)
    await live_client.delete(
        f"{PERSONS}/{gone['id']}",
        params={"expected_version": gone["version"]},
        headers=admin,
    )

    active = await live_client.get(PERSONS, params={"status": "active"}, headers=admin)

    assert [p["id"] for p in active.json()["items"]] == [kept["id"]]


@pytest.mark.parametrize("url", [PERSONS, CONSENTS])
@pytest.mark.parametrize(
    "cursor",
    [
        pytest.param("not-base64!", id="not-base64"),
        pytest.param("eyJ0IjogMX0=", id="time-not-text"),
        # A real id but a time without its zone: compared with stored times
        # it would fail in the database (a 500), not here.
        pytest.param(
            "eyJ0IjogIjIwMjYtMTItMDFUMTA6MDA6MDAiLCAiaWQiOiAiMDAwMDAwMDAtMDAwMC0w"
            "MDAwLTAwMDAtMDAwMDAwMDAwMDAxIn0=",
            id="naive-time",
        ),
    ],
)
async def test_bad_cursor(
    live_client: AsyncClient, admin: dict[str, str], url: str, cursor: str
) -> None:
    response = await live_client.get(url, params={"cursor": cursor}, headers=admin)

    assert response.status_code == 400
    assert error_of(response)["details"] == {"fields": ["query.cursor"]}


async def test_reading_is_audited_with_what_was_shown(
    live_client: AsyncClient, admin: dict[str, str], live_sessions: Sessions
) -> None:
    # BE-FR-74: every access to personal data.
    person, consent = await new_person(live_client, admin)

    await live_client.get(PERSONS, params={"status": "active"}, headers=admin)
    await live_client.get(CONSENTS, headers=admin)

    (persons,) = await entries(live_sessions, "person.list")
    (consents,) = await entries(live_sessions, "consent.list")
    assert persons.access_context["person_ids"] == [person["id"]]
    assert persons.access_context["status"] == "active"
    assert consents.access_context["consent_ids"] == [consent["id"]]
    assert persons.object_type is AuditObjectType.PERSON
    assert consents.object_type is AuditObjectType.CONSENT
    assert LABEL not in repr(persons.access_context)
