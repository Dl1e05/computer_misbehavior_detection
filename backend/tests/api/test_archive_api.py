"""Archive search over HTTP (SRS §8.6, §13.7, BE-FR-52, T-ARC-06)."""

import base64
import json
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import AuditEntry, Camera, Clip, Incident
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.incident import (
    SEVERITY_BY_TYPE,
    ClipRecordState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
)

ARCHIVE = "/api/v1/archive/clips"
DAY = datetime(2026, 12, 10, tzinfo=UTC)
Headers = Callable[[Role], Awaitable[dict[str, str]]]
MakeCamera = Callable[[str], Awaitable[Camera]]
Add = Callable[..., Awaitable[Clip]]


@pytest.fixture
def add(db_session: AsyncSession, make_camera: MakeCamera) -> Add:
    cameras: dict[str, Camera] = {}

    async def make(
        *,
        at: datetime = DAY,
        camera: str = "cam-01",
        incident_type: IncidentType = IncidentType.FALL,
        status: IncidentStatus = IncidentStatus.CONFIRMED,
        state: ClipRecordState = ClipRecordState.AVAILABLE,
        window_shift: timedelta = timedelta(0),
    ) -> Clip:
        if camera not in cameras:
            cameras[camera] = await make_camera(camera)
        incident = Incident(
            incident_type=incident_type,
            severity=SEVERITY_BY_TYPE[incident_type],
            status=status,
            camera_id=cameras[camera].id,
            occurred_at=at,
            created_received_at=at,
            model_version="fall-1.0",
            **(
                {"measures": "Called the guard"}
                if status is IncidentStatus.CLOSED
                else {}
            ),
        )
        db_session.add(incident)
        await db_session.flush()
        trigger = at + window_shift
        clip = Clip(
            incident_id=incident.id,
            start_at=trigger - timedelta(seconds=5),
            end_at=trigger + timedelta(seconds=5),
            state=state,
            error_code="CLIP_TOO_LARGE" if state is ClipRecordState.ERROR else None,
        )
        if state is ClipRecordState.AVAILABLE:
            clip.location = f"incidents/{incident.id}/clips/secret-key.mp4"
            clip.size_bytes = 10
            clip.checksum = "sha256:00"
        db_session.add(clip)
        await db_session.flush()
        return clip

    return make


async def search(
    client: AsyncClient, headers: dict[str, str], **params: Any
) -> dict[str, Any]:
    response = await client.get(ARCHIVE, params=params, headers=headers)
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def ids(body: dict[str, Any]) -> list[str]:
    return [item["clip_id"] for item in body["items"]]


async def searches(db_session: AsyncSession) -> list[AuditEntry]:
    rows = await db_session.scalars(
        select(AuditEntry)
        .where(AuditEntry.action == "archive.search")
        .order_by(AuditEntry.id)
    )
    return list(rows)


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_a_card_per_clip_newest_first(
    client: AsyncClient,
    headers_for: Headers,
    db_session: AsyncSession,
    add: Add,
    role: Role,
) -> None:
    old = await add(at=DAY - timedelta(days=1))
    new = await add(at=DAY, state=ClipRecordState.ERROR)
    headers = await headers_for(role)

    response = await client.get(ARCHIVE, headers=headers)

    body = response.json()
    assert ids(body) == [str(new.id), str(old.id)]
    assert body["next_cursor"] is None
    card = body["items"][0]
    camera = await db_session.get_one(
        Camera, (await db_session.get_one(Incident, new.incident_id)).camera_id
    )
    assert card == {
        "clip_id": str(new.id),
        "incident_id": str(new.incident_id),
        "incident_type": "fall",
        "severity": "HIGH",
        "status": "CONFIRMED",
        "occurred_at": "2026-12-10T00:00:00Z",
        "camera": {"id": str(camera.id), "code": "cam-01", "name": "Camera cam-01"},
        # A failed clip is listed too (BE-FR-51).
        "clip_state": "error",
        "start_at": "2026-12-09T23:59:55Z",
        "end_at": "2026-12-10T00:00:05Z",
        "covers_incident": True,
    }
    # §13.6: no storage key, no link, nothing of the camera's source.
    assert "secret-key" not in response.text
    assert "rtsp" not in response.text
    assert "url" not in card


async def test_a_deleted_clip_is_still_listed(
    client: AsyncClient, headers_for: Headers, add: Add
) -> None:
    # Retention keeps the record (§13.10): the archive says it existed.
    kept = await add(at=DAY)
    deleted = await add(at=DAY - timedelta(days=1), state=ClipRecordState.DELETED)
    headers = await headers_for(Role.OPERATOR)

    body = await search(client, headers)
    only_deleted = await search(client, headers, clip_state="deleted")

    assert ids(body) == [str(kept.id), str(deleted.id)]
    assert body["items"][1]["clip_state"] == "deleted"
    assert ids(only_deleted) == [str(deleted.id)]


async def test_incidents_without_a_clip_are_not_listed(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession, add: Add
) -> None:
    clip = await add()
    incident = await db_session.get_one(Incident, clip.incident_id)
    # A suspicion never confirmed has no clip (BE-FR-49).
    db_session.add(
        Incident(
            incident_type=IncidentType.FIGHT,
            severity=Severity.CRITICAL,
            status=IncidentStatus.NOT_CONFIRMED,
            camera_id=incident.camera_id,
            occurred_at=DAY,
            created_received_at=DAY,
            model_version="fight-1.0",
        )
    )
    await db_session.flush()

    body = await search(client, await headers_for(Role.OPERATOR))

    assert ids(body) == [str(clip.id)]


@pytest.mark.acceptance("T-ARC-06")
async def test_filters(client: AsyncClient, headers_for: Headers, add: Add) -> None:
    fall = await add(at=DAY)
    fight = await add(
        at=DAY + timedelta(hours=1),
        incident_type=IncidentType.FIGHT,
        status=IncidentStatus.CLOSED,
        camera="cam-02",
        state=ClipRecordState.UNAVAILABLE,
    )
    false_alarm = await add(
        at=DAY + timedelta(days=1), status=IncidentStatus.FALSE_ALARM
    )
    headers = await headers_for(Role.OPERATOR)
    fight_card = (await search(client, headers, incident_type="fight"))["items"][0]

    async def found(**params: Any) -> set[str]:
        return set(ids(await search(client, headers, **params)))

    assert await found(incident_type="fall") == {str(fall.id), str(false_alarm.id)}
    assert await found(status="CLOSED") == {str(fight.id)}
    # Several values of one filter: any of them.
    assert await found(status=["CLOSED", "FALSE_ALARM"]) == {
        str(fight.id),
        str(false_alarm.id),
    }
    assert await found(clip_state="unavailable") == {str(fight.id)}
    assert await found(camera_id=fight_card["camera"]["id"]) == {str(fight.id)}
    # from is included, to is not.
    assert await found(
        **{"from": DAY.isoformat(), "to": (DAY + timedelta(hours=1)).isoformat()}
    ) == {str(fall.id)}
    assert await found(**{"from": (DAY + timedelta(hours=1)).isoformat()}) == {
        str(fight.id),
        str(false_alarm.id),
    }
    # Different filters: all of them.
    assert await found(incident_type="fall", status="CONFIRMED") == {str(fall.id)}
    assert await found(incident_type="fight", clip_state="available") == set()


async def test_paging_lists_every_clip_once(
    client: AsyncClient, headers_for: Headers, add: Add
) -> None:
    # Three at one moment: the clip id decides their order.
    same = [await add(at=DAY) for _ in range(3)]
    older = [await add(at=DAY - timedelta(minutes=n)) for n in (1, 2)]
    headers = await headers_for(Role.OPERATOR)

    seen: list[str] = []
    cursor = None
    pages = 0
    # Bounded: a cursor that repeats a page must fail, not loop forever.
    for _ in range(10):
        params: dict[str, Any] = {"limit": 2}
        if cursor:
            params["cursor"] = cursor
        body = await search(client, headers, **params)
        seen += ids(body)
        pages += 1
        cursor = body["next_cursor"]
        if cursor is None:
            break

    assert pages == 3
    assert seen == sorted((str(c.id) for c in same), reverse=True) + [
        str(c.id) for c in older
    ]


async def test_a_full_last_page_has_no_cursor(
    client: AsyncClient, headers_for: Headers, add: Add
) -> None:
    for _ in range(2):
        await add()

    body = await search(client, await headers_for(Role.OPERATOR), limit=2)

    assert (len(body["items"]), body["next_cursor"]) == (2, None)


def cursor_of(value: object) -> str:
    return base64.urlsafe_b64encode(json.dumps(value).encode()).decode()


@pytest.mark.parametrize(
    "cursor",
    [
        "not base64 !",
        cursor_of([1, 2]),
        cursor_of({"occurred_at": "2026-12-10T00:00:00Z"}),
        cursor_of({"occurred_at": 5, "clip_id": str(uuid.uuid4())}),
        cursor_of({"occurred_at": "yesterday", "clip_id": str(uuid.uuid4())}),
        cursor_of({"occurred_at": "2026-12-10T00:00:00", "clip_id": str(uuid.uuid4())}),
        cursor_of({"occurred_at": "2026-12-10T00:00:00Z", "clip_id": "not-a-uuid"}),
        "A" * 513,
    ],
)
async def test_a_cursor_not_ours_is_refused(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession, cursor: str
) -> None:
    response = await client.get(
        ARCHIVE, params={"cursor": cursor}, headers=await headers_for(Role.OPERATOR)
    )

    assert response.status_code == 400
    assert response.json()["error"]["details"] == {"fields": ["query.cursor"]}
    assert await searches(db_session) == []


@pytest.mark.parametrize(
    "params",
    [
        {"from": "2026-12-10T00:00:00"},  # no time zone
        {"limit": 0},
        {"limit": 201},
        {"clip_state": "lost"},
        {"status": "OPEN"},
    ],
)
async def test_bad_filters_are_refused(
    client: AsyncClient, headers_for: Headers, params: dict[str, Any]
) -> None:
    response = await client.get(
        ARCHIVE, params=params, headers=await headers_for(Role.OPERATOR)
    )

    assert response.status_code == 400


async def test_a_window_away_from_the_incident_is_flagged(
    client: AsyncClient, headers_for: Headers, add: Add
) -> None:
    # §13.7: the window must hold the incident's time to show that incident.
    await add(window_shift=timedelta(seconds=30))

    body = await search(client, await headers_for(Role.OPERATOR))

    assert body["items"][0]["covers_incident"] is False


async def test_each_search_is_audited(
    client: AsyncClient, headers_for: Headers, db_session: AsyncSession, add: Add
) -> None:
    for _ in range(3):
        await add()
    headers = await headers_for(Role.HEAD_OF_SECURITY)
    camera_id = str(uuid.uuid4())

    first = await search(client, headers, limit=2)
    await search(
        client,
        headers,
        limit=2,
        cursor=first["next_cursor"],
        # Several, so the stored order is not right by chance.
        status=["IN_PROGRESS", "CONFIRMED", "NEW", "CLOSED"],
        incident_type="fall",
        clip_state="available",
        **{"from": "2026-12-01T00:00:00+00:00", "to": "2026-12-31T00:00:00+00:00"},
    )
    await search(client, headers, camera_id=camera_id)

    one, two, three = await searches(db_session)
    assert (one.result, one.actor_role, one.object_type, one.object_id) == (
        AuditResult.SUCCESS,
        Role.HEAD_OF_SECURITY,
        AuditObjectType.CLIP,
        None,
    )
    context = one.access_context
    assert (context["results"], "next_page" in context, "status" in context) == (
        2,
        False,
        False,
    )
    assert {
        key: two.access_context[key]
        for key in (
            "status",
            "incident_type",
            "clip_state",
            "from",
            "to",
            "next_page",
            "results",
        )
    } == {
        "status": ["CLOSED", "CONFIRMED", "IN_PROGRESS", "NEW"],
        "incident_type": ["fall"],
        "clip_state": ["available"],
        "from": "2026-12-01T00:00:00+00:00",
        "to": "2026-12-31T00:00:00+00:00",
        "next_page": True,
        "results": 1,
    }
    assert (three.access_context["camera_id"], three.access_context["results"]) == (
        camera_id,
        0,
    )


async def test_the_administrator_cannot_search(
    client: AsyncClient, headers_for: Headers
) -> None:
    response = await client.get(ARCHIVE, headers=await headers_for(Role.ADMINISTRATOR))

    assert response.status_code == 403


async def test_no_search_without_login(client: AsyncClient) -> None:
    assert (await client.get(ARCHIVE)).status_code == 401
