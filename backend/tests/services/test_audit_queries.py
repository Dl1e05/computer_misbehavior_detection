"""Reading the Audit Log (SRS §8.9, §10 rows 21-23, BE-FR-76)."""

import base64
from datetime import timedelta

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import Role
from app.services.audit_queries import AuditFilters, Viewer, search
from app.services.paging import InvalidCursor

T = AuditObjectType
ALL = AuditFilters()


@pytest.fixture
async def users(db_session: AsyncSession) -> dict[str, User]:
    made = {
        name: User(login=name, password_hash="x", role=role)
        for name, role in [
            ("op", Role.OPERATOR),
            ("op2", Role.OPERATOR),
            ("hos", Role.HEAD_OF_SECURITY),
            ("adm", Role.ADMINISTRATOR),
        ]
    }
    db_session.add_all(made.values())
    await db_session.flush()
    return made


def viewer(user: User) -> Viewer:
    return Viewer(id=user.id, role=user.role)


async def add(
    session: AsyncSession,
    action: str,
    object_type: AuditObjectType,
    actor: User | None,
    *,
    object_id: str | None = None,
    result: AuditResult = AuditResult.SUCCESS,
) -> None:
    session.add(
        AuditEntry(
            actor_id=None if actor is None else actor.id,
            actor_role=None if actor is None else actor.role,
            action=action,
            object_type=object_type,
            object_id=object_id,
            result=result,
        )
    )
    await session.flush()


@pytest.fixture
async def entries(db_session: AsyncSession, users: dict[str, User]) -> None:
    """One entry of each kind; the action names say whose and what."""
    op, op2, hos, adm = users["op"], users["op2"], users["hos"], users["adm"]
    await add(db_session, "op.incident", T.INCIDENT, op, object_id="inc-1")
    await add(db_session, "op.login", T.USER, op)
    await add(db_session, "op.candidate_view", T.IDENTIFICATION, op)
    await add(db_session, "op2.clip", T.CLIP, op2, object_id="inc-2")
    await add(db_session, "hos.identification", T.IDENTIFICATION, hos)
    await add(db_session, "hos.login", T.USER, hos)
    await add(db_session, "adm.camera", T.CAMERA, adm)
    await add(
        db_session,
        "adm.denied_participant",
        T.PARTICIPANT,
        adm,
        result=AuditResult.DENIED,
    )
    await add(db_session, "adm.face_db", T.PERSON, adm)
    await add(db_session, "system.privacy_violation", T.EVENT, None)
    await add(db_session, "system.timer", T.INCIDENT, None, object_id="inc-1")


async def actions(
    session: AsyncSession, who: Viewer, filters: AuditFilters = ALL
) -> set[str]:
    page = await search(session, who, filters, limit=200)
    return {row.entry.action for row in page.rows}


# Who sees what


@pytest.mark.usefixtures("entries")
async def test_operator_sees_own_entries_only(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    # Row 21; not even their own identification entry (§8.9).
    assert await actions(db_session, viewer(users["op"])) == {
        "op.incident",
        "op.login",
    }


@pytest.mark.usefixtures("entries")
async def test_administrator_sees_own_entries_only(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    # Their management actions and their own denied attempts; nothing of
    # anyone else, no incident entries of others (BE-FR-71).
    assert await actions(db_session, viewer(users["adm"])) == {
        "adm.camera",
        "adm.denied_participant",
        "adm.face_db",
    }


@pytest.mark.usefixtures("entries")
async def test_head_of_security_sees_incidents_identification_and_own(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    # Rows 21-23: no one else's logins, cameras or Face DB entries.
    assert await actions(db_session, viewer(users["hos"])) == {
        "op.incident",
        "op.candidate_view",
        "op2.clip",
        "hos.identification",
        "hos.login",
        "adm.denied_participant",
        "system.privacy_violation",
        "system.timer",
    }


@pytest.mark.usefixtures("entries")
async def test_a_role_without_audit_rights_sees_nothing(
    db_session: AsyncSession, users: dict[str, User], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "app.services.audit_queries.has_permission", lambda role, permission: False
    )

    assert await actions(db_session, viewer(users["hos"])) == set()


async def test_entries_about_ones_own_account_are_ones_own(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    op = users["op"]
    # A wrong password typed for op's login: no actor, op's account.
    await add(
        db_session,
        "auth.login_failed",
        T.USER,
        None,
        object_id=str(op.id),
        result=AuditResult.DENIED,
    )
    # Done to op's account by the administrator.
    await add(db_session, "adm.user_change", T.USER, users["adm"], object_id=str(op.id))
    # The same id on another kind of object is not about op's account.
    await add(
        db_session,
        "hos.identification_same_id",
        T.IDENTIFICATION,
        users["hos"],
        object_id=str(op.id),
    )
    # An unknown login: it names no account.
    await add(
        db_session, "auth.login_failed.unknown", T.USER, None, result=AuditResult.DENIED
    )

    assert await actions(db_session, viewer(op)) == {
        "auth.login_failed",
        "adm.user_change",
    }
    assert await actions(db_session, viewer(users["adm"])) == {"adm.user_change"}
    assert await actions(db_session, viewer(users["op2"])) == set()


@pytest.mark.usefixtures("entries")
@pytest.mark.parametrize(
    "filters",
    [
        pytest.param("hos", id="another-actor"),
        pytest.param(AuditFilters(object_type=T.IDENTIFICATION), id="identification"),
        pytest.param(AuditFilters(action="op2.clip"), id="another-users-action"),
    ],
)
async def test_no_filter_reaches_past_the_rule(
    db_session: AsyncSession, users: dict[str, User], filters: AuditFilters | str
) -> None:
    if isinstance(filters, str):
        filters = AuditFilters(actor_id=users[filters].id)

    assert await actions(db_session, viewer(users["op"]), filters) == set()


# Filters (as the Head of Security)


@pytest.mark.usefixtures("entries")
async def test_filters(db_session: AsyncSession, users: dict[str, User]) -> None:
    hos = viewer(users["hos"])

    assert await actions(db_session, hos, AuditFilters(actor_id=users["op"].id)) == {
        "op.incident",
        "op.candidate_view",
    }
    assert await actions(db_session, hos, AuditFilters(action="op2.clip")) == {
        "op2.clip"
    }
    assert await actions(db_session, hos, AuditFilters(object_type=T.EVENT)) == {
        "system.privacy_violation"
    }
    assert await actions(db_session, hos, AuditFilters(result=AuditResult.DENIED)) == {
        "adm.denied_participant"
    }


@pytest.mark.usefixtures("entries")
async def test_all_entries_for_one_incident(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    # BE-FR-76: by the people and by the system; not another incident's.
    await add(db_session, "system.other_timer", T.INCIDENT, None, object_id="inc-9")
    filters = AuditFilters(object_type=T.INCIDENT, object_id="inc-1")

    assert await actions(db_session, viewer(users["hos"]), filters) == {
        "op.incident",
        "system.timer",
    }


@pytest.mark.usefixtures("entries")
async def test_time_range_includes_its_start_not_its_end(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    # Written by the app, every entry here has the transaction's now().
    at = await db_session.scalar(select(func.max(AuditEntry.occurred_at)))
    assert at is not None
    hos = viewer(users["hos"])
    tick = timedelta(microseconds=1)

    assert len(await actions(db_session, hos, AuditFilters(occurred_from=at))) == 8
    assert await actions(db_session, hos, AuditFilters(occurred_to=at)) == set()
    assert await actions(db_session, hos, AuditFilters(occurred_from=at + tick)) == (
        set()
    )
    window = AuditFilters(occurred_from=at, occurred_to=at + tick)
    assert len(await actions(db_session, hos, window)) == 8


@pytest.mark.usefixtures("entries")
async def test_actor_login_is_shown(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    page = await search(db_session, viewer(users["hos"]), ALL, limit=200)

    logins = {row.entry.action: row.actor_login for row in page.rows}
    assert logins["op.incident"] == "op"
    assert logins["system.timer"] is None


# Paging


async def test_pages_newest_first_without_repeats(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    op = users["op"]
    for n in range(5):
        await add(db_session, f"op.{n}", T.INCIDENT, op)

    seen: list[str] = []
    cursor = None
    sizes = []
    # Bounded: a cursor that is ignored would give the first page forever.
    for _ in range(5):
        page = await search(db_session, viewer(op), ALL, limit=2, cursor=cursor)
        sizes.append(len(page.rows))
        seen += [row.entry.action for row in page.rows]
        if page.next_cursor is None:
            break
        cursor = page.next_cursor
        # Written while paging: newer, so never on a later page.
        await add(db_session, "op.later", T.INCIDENT, op)

    assert sizes == [2, 2, 1]
    assert seen == ["op.4", "op.3", "op.2", "op.1", "op.0"]


async def test_last_full_page_has_no_cursor(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    for n in range(2):
        await add(db_session, f"op.{n}", T.INCIDENT, users["op"])

    page = await search(db_session, viewer(users["op"]), ALL, limit=2)

    assert (len(page.rows), page.next_cursor) == (2, None)


def b64(text: str) -> str:
    return base64.urlsafe_b64encode(text.encode()).decode()


@pytest.mark.parametrize(
    "cursor",
    [
        "not base64!",
        b64("not json"),
        b64("[1]"),
        b64('{"id": "1"}'),
        b64('{"id": true}'),
        b64('{"id": 0}'),
        b64('{"id": 9223372036854775808}'),
        b64("{}"),
    ],
)
async def test_a_cursor_not_ours_is_refused(
    db_session: AsyncSession, users: dict[str, User], cursor: str
) -> None:
    with pytest.raises(InvalidCursor):
        await search(db_session, viewer(users["op"]), ALL, limit=2, cursor=cursor)


async def test_a_valid_cursor_for_the_largest_id(
    db_session: AsyncSession, users: dict[str, User]
) -> None:
    page = await search(
        db_session,
        viewer(users["op"]),
        ALL,
        limit=2,
        cursor=b64('{"id": 9223372036854775807}'),
    )

    assert page.rows == []
