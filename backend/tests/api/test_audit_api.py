"""The Audit Log over HTTP (SRS §8.9, §10 rows 21-24, BE-FR-76)."""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.permissions import ROLE_PERMISSIONS, Permission
from app.db.models import AuditEntry, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role

Headers = Callable[[Role], Awaitable[dict[str, str]]]

AUDIT = "/api/v1/audit"
T = AuditObjectType
INCIDENT_ID = "6a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


async def logged_in(
    db_session: AsyncSession, headers_for: Headers, role: Role
) -> tuple[dict[str, str], User]:
    """Headers and the user; logging in writes the user's auth.login entry."""
    headers = await headers_for(role)
    user = (await db_session.scalars(select(User).where(User.role == role))).one()
    return headers, user


async def add(
    session: AsyncSession,
    action: str,
    object_type: AuditObjectType,
    actor: User | None,
    **fields: Any,
) -> None:
    session.add(
        AuditEntry(
            actor_id=None if actor is None else actor.id,
            actor_role=None if actor is None else actor.role,
            action=action,
            object_type=object_type,
            result=fields.pop("result", AuditResult.SUCCESS),
            **fields,
        )
    )
    await session.flush()


async def get(
    client: AsyncClient, headers: dict[str, str], **params: Any
) -> dict[str, Any]:
    response = await client.get(AUDIT, headers=headers, params=params)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def actions(body: dict[str, Any]) -> list[str]:
    return [item["action"] for item in body["items"]]


async def test_not_logged_in_is_401(client: AsyncClient) -> None:
    response = await client.get(AUDIT)

    assert response.status_code == 401


async def test_each_role_sees_its_share(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    op_headers, op = await logged_in(db_session, headers_for, Role.OPERATOR)
    hos_headers, hos = await logged_in(db_session, headers_for, Role.HEAD_OF_SECURITY)
    adm_headers, adm = await logged_in(db_session, headers_for, Role.ADMINISTRATOR)
    await add(db_session, "op.incident", T.INCIDENT, op, object_id=INCIDENT_ID)
    await add(db_session, "op.candidate_view", T.IDENTIFICATION, op)
    await add(db_session, "adm.camera", T.CAMERA, adm)
    await add(db_session, "system.timer", T.INCIDENT, None, object_id=INCIDENT_ID)

    # Newest first; each with its own login entry (row 21).
    assert actions(await get(client, op_headers)) == ["op.incident", "auth.login"]
    assert actions(await get(client, adm_headers)) == ["adm.camera", "auth.login"]
    # Rows 22-23: incidents and identification of everyone, its own login;
    # not the others' logins or the camera change.
    assert actions(await get(client, hos_headers)) == [
        "system.timer",
        "op.candidate_view",
        "op.incident",
        "auth.login",
    ]
    hos_login = (await get(client, hos_headers, action="auth.login"))["items"]
    assert [item["actor_id"] for item in hos_login] == [str(hos.id)]


async def test_failed_logins_on_ones_account_are_shown_to_its_owner(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    op_headers, op = await logged_in(db_session, headers_for, Role.OPERATOR)
    hos_headers, _ = await logged_in(db_session, headers_for, Role.HEAD_OF_SECURITY)
    for login in (op.login, "nobody-here"):
        response = await client.post(
            "/api/v1/auth/login", json={"login": login, "password": "wrong-password"}
        )
        assert response.status_code == 401

    mine = await get(client, op_headers, action="auth.login_failed")
    assert [(i["object_id"], i["result"]) for i in mine["items"]] == [
        (str(op.id), "DENIED")
    ]
    assert (await get(client, hos_headers, action="auth.login_failed"))["items"] == []


async def test_any_audit_permission_lets_in(
    client: AsyncClient,
    headers_for: Headers,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A role with incident entries only (none today): the gate and the
    # search follow the same permissions.
    headers, _ = await logged_in(db_session, headers_for, Role.HEAD_OF_SECURITY)
    await add(db_session, "system.timer", T.INCIDENT, None)
    monkeypatch.setitem(
        ROLE_PERMISSIONS,
        Role.HEAD_OF_SECURITY,
        frozenset({Permission.AUDIT_VIEW_INCIDENTS}),
    )

    # Its own login is not an incident entry.
    assert actions(await get(client, headers)) == ["system.timer"]


async def test_entry_as_shown(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    headers, op = await logged_in(db_session, headers_for, Role.OPERATOR)
    await add(
        db_session,
        "incident.transition",
        T.INCIDENT,
        op,
        object_id=INCIDENT_ID,
        result=AuditResult.FAILED,
        reason="VERSION_CHANGED",
        access_context={"request_id": "req-5"},
    )

    (item,) = (await get(client, headers, action="incident.transition"))["items"]

    entry = await db_session.scalar(
        select(AuditEntry).where(AuditEntry.action == "incident.transition")
    )
    assert entry is not None
    assert item == {
        "id": entry.id,
        "occurred_at": item["occurred_at"],
        "actor_id": str(op.id),
        "actor_login": op.login,
        "actor_role": "OPERATOR",
        "action": "incident.transition",
        "object_type": "incident",
        "object_id": INCIDENT_ID,
        "result": "FAILED",
        "reason": "VERSION_CHANGED",
        "access_context": {"request_id": "req-5"},
    }


async def test_filters_reach_the_search(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    headers, hos = await logged_in(db_session, headers_for, Role.HEAD_OF_SECURITY)
    _, op = await logged_in(db_session, headers_for, Role.OPERATOR)
    await add(db_session, "a", T.INCIDENT, op, object_id=INCIDENT_ID)
    await add(db_session, "b", T.INCIDENT, None, object_id=str(uuid.uuid4()))
    await add(db_session, "c", T.CLIP, op, result=AuditResult.DENIED)

    by_incident = await get(
        client, headers, object_type="incident", object_id=INCIDENT_ID
    )
    assert actions(by_incident) == ["a"]
    assert actions(await get(client, headers, actor=str(op.id))) == ["c", "a"]
    assert actions(await get(client, headers, result="DENIED")) == ["c"]
    in_the_past = await get(client, headers, to="2000-01-01T00:00:00Z")
    assert in_the_past["items"] == []
    # from == to is an empty range, not an error.
    moment = "2026-12-10T09:00:00Z"
    empty = await get(client, headers, **{"from": moment, "to": moment})
    assert empty["items"] == []


async def test_pages_end_to_end(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession
) -> None:
    headers, op = await logged_in(db_session, headers_for, Role.OPERATOR)
    for n in range(3):
        await add(db_session, f"op.{n}", T.INCIDENT, op)

    seen: list[str] = []
    params: dict[str, Any] = {"limit": 2}
    # Bounded: a cursor that is ignored would give the first page forever.
    for _ in range(5):
        body = await get(client, headers, **params)
        seen += actions(body)
        if body["next_cursor"] is None:
            break
        params["cursor"] = body["next_cursor"]

    assert seen == ["op.2", "op.1", "op.0", "auth.login"]


@pytest.mark.parametrize(
    ("params", "fields"),
    [
        (
            {"from": "2026-12-10T10:00:00Z", "to": "2026-12-10T09:00:00Z"},
            ["query.from", "query.to"],
        ),
        ({"from": "2026-12-10T10:00:00"}, ["query.from"]),  # no time zone
        ({"object_type": "spaceship"}, ["query.object_type"]),
        ({"result": "MAYBE"}, ["query.result"]),
        ({"actor": "not-a-uuid"}, ["query.actor"]),
        ({"cursor": "not-ours"}, ["query.cursor"]),
        ({"limit": 0}, ["query.limit"]),
        ({"limit": 201}, ["query.limit"]),
        ({"action": "a\x00b"}, ["query.action"]),
        ({"object_id": "x" * 129}, ["query.object_id"]),
    ],
)
async def test_bad_query_is_400(
    client: AsyncClient,
    headers_for: Headers,
    params: dict[str, Any],
    fields: list[str],
) -> None:
    response = await client.get(
        AUDIT, headers=await headers_for(Role.OPERATOR), params=params
    )

    assert response.status_code == 400
    assert response.json()["error"]["details"]["fields"] == fields


@pytest.mark.parametrize("method", ["POST", "PUT", "PATCH", "DELETE"])
@pytest.mark.acceptance("T-AU-02")
async def test_the_audit_cannot_be_changed(
    client: AsyncClient, headers_for: Headers, method: str
) -> None:
    # Row 24: no endpoint writes or deletes an entry.
    response = await client.request(
        method, AUDIT, headers=await headers_for(Role.HEAD_OF_SECURITY)
    )

    assert response.status_code == 405
