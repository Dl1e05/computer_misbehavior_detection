"""Clip link, content and retry over HTTP (SRS §8.6, §13.6, §13.8, T-ARC-04).

Live sessions: refusals roll the request's session back and must still save
their audit entry. The storage is an in-memory stand-in;
tests/archive/test_clip_storage.py reads the real one.
"""

import io
import logging
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select, text, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.archive.links import ClipLink, sign
from app.archive.storage import ClipStorage, NoSuchObject, ObjectStream, StorageError
from app.auth.passwords import hash_password
from app.auth.sessions import LoginPolicy, login
from app.config import Settings
from app.db.models import AuditEntry, Camera, Clip, Incident, Notification, User
from app.domain.audit import AuditObjectType, AuditResult
from app.domain.camera import CameraSourceType
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
)
from app.domain.notification import NotificationKind
from app.main import create_app

PASSWORD = "correct-horse-battery"
Sessions = async_sessionmaker[AsyncSession]
VIDEO = b"\x00\x00\x00\x18ftypisom" + bytes(range(256)) * 20


class _Response:
    """What MinIO's get_object gives, enough for ObjectStream."""

    def __init__(self, data: bytes) -> None:
        self._data = io.BytesIO(data)
        self.closes = 0

    def read(self, amount: int) -> bytes:
        return self._data.read(amount)

    def close(self) -> None:
        self.closes += 1

    def release_conn(self) -> None:
        pass


class MemoryStorage(ClipStorage):
    def __init__(self) -> None:
        super().__init__(
            host="unused", port=1, access_key="key", secret_key="secret-key"
        )
        self.objects: dict[str, bytes] = {}
        self.down = False
        self.opened: list[_Response] = []
        # Run as the content is opened, while the request is in progress.
        self.on_open: Callable[[], Awaitable[None]] | None = None

    async def size_of(self, key: str) -> int | None:
        if self.down:
            raise StorageError("clip storage failed: MaxRetryError")
        data = self.objects.get(key)
        return None if data is None else len(data)

    async def open(
        self, key: str, *, offset: int = 0, length: int | None = None
    ) -> ObjectStream:
        if self.on_open is not None:
            await self.on_open()
        if key not in self.objects:
            raise NoSuchObject(key)
        data = self.objects[key]
        end = len(data) if length is None else offset + length
        response = _Response(data[offset:end])
        self.opened.append(response)
        return ObjectStream(self, response)


@pytest.fixture
def storage() -> MemoryStorage:
    return MemoryStorage()


@pytest.fixture
async def api(
    live_sessions: Sessions, storage: MemoryStorage
) -> AsyncIterator[AsyncClient]:
    app = create_app()
    # What the app's startup does.
    app.state.session_factory = live_sessions
    app.state.clip_storage = storage
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@dataclass(frozen=True)
class Caller:
    id: uuid.UUID
    role: Role
    headers: dict[str, str]


MakeCaller = Callable[[Role], Awaitable[Caller]]


@pytest.fixture
def caller(live_sessions: Sessions, migrated_db: Settings) -> MakeCaller:
    async def make(role: Role) -> Caller:
        name = f"{role.value.lower()}-{uuid.uuid4().hex[:6]}"
        async with live_sessions() as session:
            user = User(login=name, password_hash=hash_password(PASSWORD), role=role)
            session.add(user)
            await session.flush()
            new = await login(
                session,
                name,
                PASSWORD,
                policy=LoginPolicy.from_settings(migrated_db),
                now=datetime.now(UTC),
            )
            await session.commit()
            return Caller(user.id, role, {"Authorization": f"Bearer {new.token}"})

    return make


MakeClip = Callable[..., Awaitable[Clip]]


@pytest.fixture
def make_clip(live_sessions: Sessions, storage: MemoryStorage) -> MakeClip:
    async def make(
        state: ClipRecordState = ClipRecordState.AVAILABLE,
        *,
        error_code: str | None = None,
        status: IncidentStatus = IncidentStatus.IN_PROGRESS,
    ) -> Clip:
        end = datetime.now(UTC) - timedelta(minutes=5)
        async with live_sessions() as session:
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
                occurred_at=end - timedelta(seconds=5),
                created_received_at=end - timedelta(seconds=5),
                model_version="fall-1.0",
                clip_state={
                    ClipRecordState.AVAILABLE: ClipState.AVAILABLE,
                    ClipRecordState.PENDING: ClipState.PENDING,
                    ClipRecordState.DELETED: ClipState.DELETED,
                }.get(state, ClipState.UNAVAILABLE),
            )
            session.add(incident)
            await session.flush()
            clip = Clip(
                incident_id=incident.id,
                start_at=end - timedelta(seconds=10),
                end_at=end,
                state=state,
                error_code=error_code,
                attempts=3,
            )
            if state is ClipRecordState.AVAILABLE:
                clip.location = f"incidents/{incident.id}/clips/x.mp4"
                clip.size_bytes = len(VIDEO)
                clip.checksum = "sha256:00"
                storage.objects[clip.location] = VIDEO
            session.add(clip)
            await session.commit()
            return clip

    return make


async def no_clip_incident(live_sessions: Sessions) -> uuid.UUID:
    # A suspicion that was never confirmed has no clip (BE-FR-49).
    async with live_sessions() as session:
        camera = Camera(
            code=f"cam-{uuid.uuid4().hex[:6]}",
            name="Camera",
            source_type=CameraSourceType.RTSP,
            source_ref="rtsp://media-server/cam",
        )
        session.add(camera)
        await session.flush()
        incident = Incident(
            incident_type=IncidentType.FIGHT,
            severity=Severity.CRITICAL,
            status=IncidentStatus.NOT_CONFIRMED,
            camera_id=camera.id,
            occurred_at=datetime.now(UTC),
            created_received_at=datetime.now(UTC),
            model_version="fight-1.0",
            clip_state=ClipState.NOT_REQUIRED,
        )
        session.add(incident)
        await session.commit()
        return incident.id


async def entries(live_sessions: Sessions, action: str) -> list[AuditEntry]:
    async with live_sessions() as session:
        rows = await session.scalars(
            select(AuditEntry)
            .where(AuditEntry.action == action)
            .order_by(AuditEntry.id)
        )
        return list(rows)


async def get_link(api: AsyncClient, clip: Clip, who: Caller) -> dict[str, Any]:
    response = await api.get(
        f"/api/v1/incidents/{clip.incident_id}/clip", headers=who.headers
    )
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()
    return body


def token_of(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


def content_url(clip_id: uuid.UUID, token: str) -> str:
    return f"/api/v1/clips/{clip_id}/content?token={token}"


def signed(
    settings: Settings,
    clip: Clip,
    user_id: uuid.UUID,
    *,
    expires_in: timedelta = timedelta(seconds=60),
    incident_id: uuid.UUID | None = None,
    clip_id: uuid.UUID | None = None,
) -> str:
    return sign(
        ClipLink(
            clip_id=clip_id or clip.id,
            incident_id=incident_id or clip.incident_id,
            user_id=user_id,
            expires_at=datetime.now(UTC) + expires_in,
        ),
        settings.clip_link_signing_key.get_secret_value(),
    )


# The link (GET /incidents/{id}/clip)


@pytest.mark.parametrize("role", [Role.OPERATOR, Role.HEAD_OF_SECURITY])
async def test_a_link_for_an_available_clip(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    role: Role,
) -> None:
    who = await caller(role)
    clip = await make_clip()
    before = datetime.now(UTC).replace(microsecond=0)

    response = await api.get(
        f"/api/v1/incidents/{clip.incident_id}/clip", headers=who.headers
    )

    assert response.status_code == 200
    body = response.json()
    url = body.pop("url")
    expires_at = datetime.fromisoformat(body.pop("expires_at"))
    assert body == {
        "clip_id": str(clip.id),
        "incident_id": str(clip.incident_id),
        "state": "available",
        "start_at": clip.start_at.isoformat().replace("+00:00", "Z"),
        "end_at": clip.end_at.isoformat().replace("+00:00", "Z"),
        "size_bytes": len(VIDEO),
        "content_type": "video/mp4",
    }
    assert urlsplit(url).path == f"/api/v1/clips/{clip.id}/content"
    # SIGNED_LINK_TTL_SECONDS (60), in whole seconds.
    assert before + timedelta(seconds=60) <= expires_at
    assert expires_at <= datetime.now(UTC) + timedelta(seconds=60)
    assert expires_at.microsecond == 0
    # §13.6: the storage key never leaves the server.
    assert "incidents/" not in response.text
    [entry] = await entries(live_sessions, "clip.access")
    assert (entry.result, entry.actor_id, entry.actor_role, entry.object_id) == (
        AuditResult.SUCCESS,
        who.id,
        role,
        str(clip.id),
    )
    assert entry.object_type is AuditObjectType.CLIP
    assert entry.access_context["incident_id"] == str(clip.incident_id)
    assert datetime.fromisoformat(entry.access_context["expires_at"]) == expires_at


async def test_each_link_is_audited(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()

    for _ in range(3):
        await get_link(api, clip, who)

    assert len(await entries(live_sessions, "clip.access")) == 3


async def test_the_administrator_gets_no_link(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.ADMINISTRATOR)
    clip = await make_clip()

    response = await api.get(
        f"/api/v1/incidents/{clip.incident_id}/clip", headers=who.headers
    )

    assert response.status_code == 403
    assert await entries(live_sessions, "clip.access") == []
    [denied] = await entries(live_sessions, "auth.denied")
    assert denied.object_id == str(clip.incident_id)


async def test_no_link_without_login(api: AsyncClient, make_clip: MakeClip) -> None:
    clip = await make_clip()

    response = await api.get(f"/api/v1/incidents/{clip.incident_id}/clip")

    assert response.status_code == 401


@pytest.mark.parametrize("what", ["incident", "clip"])
async def test_nothing_to_link_to(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, what: str
) -> None:
    who = await caller(Role.OPERATOR)
    incident_id = (
        uuid.uuid4() if what == "incident" else await no_clip_incident(live_sessions)
    )

    response = await api.get(
        f"/api/v1/incidents/{incident_id}/clip", headers=who.headers
    )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "NOT_FOUND"
    [entry] = await entries(live_sessions, "clip.access")
    assert (entry.result, entry.reason, entry.actor_id) == (
        AuditResult.DENIED,
        "NOT_FOUND",
        who.id,
    )
    assert entry.access_context["incident_id"] == str(incident_id)


@pytest.mark.parametrize(
    ("state", "error_code"),
    [
        (ClipRecordState.PENDING, None),
        (ClipRecordState.UNAVAILABLE, None),
        (ClipRecordState.ERROR, "MEDIA_SERVER_UNAVAILABLE"),
        # Its retention period ended (§13.10).
        (ClipRecordState.DELETED, None),
    ],
)
async def test_a_clip_not_available_is_a_409_with_its_state(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    state: ClipRecordState,
    error_code: str | None,
) -> None:
    who = await caller(Role.HEAD_OF_SECURITY)
    clip = await make_clip(state, error_code=error_code)

    response = await api.get(
        f"/api/v1/incidents/{clip.incident_id}/clip", headers=who.headers
    )

    # §8.6: the state with CLIP_UNAVAILABLE, never a 5xx.
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "CLIP_UNAVAILABLE"
    assert error["details"] == {"state": state.value, "error_code": error_code}
    [entry] = await entries(live_sessions, "clip.access")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "CLIP_UNAVAILABLE")


# The content (GET /clips/{id}/content?token=)


async def test_the_link_plays_the_clip(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    storage: MemoryStorage,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    # No login header: a video element sends none.
    response = await api.get(link["url"])

    assert response.status_code == 200
    assert response.content == VIDEO
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["content-length"] == str(len(VIDEO))
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["cache-control"] == "private, no-store"
    assert "content-range" not in response.headers
    # Closed once, though both the stream's end and the fallback close it.
    assert [opened.closes for opened in storage.opened] == [1]
    # The link was the audited access; playing it adds nothing.
    assert await entries(live_sessions, "clip.content") == []


async def test_no_transaction_stays_open_while_the_clip_streams(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    storage: MemoryStorage,
) -> None:
    # A clip can take long to send; it must not hold a database connection.
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    waiting: list[int] = []

    async def count_open_transactions() -> None:
        async with live_sessions() as session:
            waiting.append(
                await session.scalar(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() "
                        "AND state LIKE 'idle in transaction%'"
                    )
                )
                or 0
            )

    storage.on_open = count_open_transactions

    response = await api.get(link["url"])

    assert response.status_code == 200
    assert waiting == [0]


@pytest.mark.parametrize(
    ("header", "start", "end"),
    [
        ("bytes=0-1", 0, 1),
        ("bytes=100-", 100, len(VIDEO) - 1),
        ("bytes=-10", len(VIDEO) - 10, len(VIDEO) - 1),
    ],
)
async def test_a_byte_range_is_played(
    api: AsyncClient,
    caller: MakeCaller,
    make_clip: MakeClip,
    header: str,
    start: int,
    end: int,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    response = await api.get(link["url"], headers={"Range": header})

    assert response.status_code == 206
    assert response.content == VIDEO[start : end + 1]
    assert response.headers["content-range"] == f"bytes {start}-{end}/{len(VIDEO)}"
    assert response.headers["content-length"] == str(end - start + 1)


async def test_a_range_past_the_end_is_a_416(
    api: AsyncClient, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    response = await api.get(link["url"], headers={"Range": f"bytes={len(VIDEO)}-"})

    assert response.status_code == 416
    assert response.headers["content-range"] == f"bytes */{len(VIDEO)}"


async def test_several_ranges_get_the_whole_clip(
    api: AsyncClient, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    response = await api.get(link["url"], headers={"Range": "bytes=0-1,5-6"})

    assert (response.status_code, response.content) == (200, VIDEO)


async def test_a_link_works_more_than_once_until_it_expires(
    api: AsyncClient, caller: MakeCaller, make_clip: MakeClip
) -> None:
    # A player asks several times (ranges, seeking) with one link.
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    for _ in range(3):
        assert (await api.get(link["url"])).status_code == 200


async def refused_content(
    api: AsyncClient, live_sessions: Sessions, url: str, status: int, code: str
) -> AuditEntry:
    response = await api.get(url)
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code
    # Nothing of the clip in a refusal.
    assert VIDEO[:8] not in response.content
    [entry] = await entries(live_sessions, "clip.content")
    assert (entry.result, entry.reason, entry.object_type) == (
        AuditResult.DENIED,
        code,
        AuditObjectType.CLIP,
    )
    return entry


@pytest.mark.acceptance("T-ARC-04")
async def test_anonymous_without_a_link(
    api: AsyncClient, live_sessions: Sessions, make_clip: MakeClip
) -> None:
    clip = await make_clip()

    entry = await refused_content(
        api, live_sessions, f"/api/v1/clips/{clip.id}/content", 401, "UNAUTHENTICATED"
    )

    assert (entry.actor_id, entry.object_id) == (None, str(clip.id))


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(
            lambda t: t[:-2] + ("AA" if t[-2:] != "AA" else "BB"), id="tampered"
        ),
        pytest.param(lambda t: "garbage", id="garbage"),
        pytest.param(lambda t: "", id="empty"),
    ],
)
@pytest.mark.acceptance("T-ARC-04")
async def test_a_tampered_link(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    change: Callable[[str], str],
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    bad = change(token_of(link["url"]))

    entry = await refused_content(
        api,
        live_sessions,
        content_url(clip.id, bad),
        401 if bad == "" else 403,
        "UNAUTHENTICATED" if bad == "" else "LINK_INVALID",
    )

    # Not signed by us: nobody is known.
    assert entry.actor_id is None


async def test_a_link_made_with_another_key(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    token = sign(
        ClipLink(
            clip.id, clip.incident_id, who.id, datetime.now(UTC) + timedelta(minutes=1)
        ),
        "another-key-" * 4,
    )

    await refused_content(
        api, live_sessions, content_url(clip.id, token), 403, "LINK_INVALID"
    )


@pytest.mark.acceptance("T-ARC-04")
async def test_an_expired_link(
    api: AsyncClient,
    live_sessions: Sessions,
    migrated_db: Settings,
    caller: MakeCaller,
    make_clip: MakeClip,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    token = signed(migrated_db, clip, who.id, expires_in=timedelta(seconds=-1))

    entry = await refused_content(
        api, live_sessions, content_url(clip.id, token), 403, "LINK_EXPIRED"
    )

    # Signed by us: it names who it was made for.
    assert (entry.actor_id, entry.actor_role) == (who.id, Role.OPERATOR)
    assert entry.access_context["incident_id"] == str(clip.incident_id)


async def test_a_link_for_another_clip(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    mine, other = await make_clip(), await make_clip()
    link = await get_link(api, mine, who)

    entry = await refused_content(
        api,
        live_sessions,
        content_url(other.id, token_of(link["url"])),
        403,
        "LINK_INVALID",
    )

    assert (entry.object_id, entry.actor_id) == (str(other.id), who.id)


@pytest.mark.acceptance("T-ARC-04")
async def test_a_link_for_another_incident(
    api: AsyncClient,
    live_sessions: Sessions,
    migrated_db: Settings,
    caller: MakeCaller,
    make_clip: MakeClip,
) -> None:
    # BE-FR-54: the clip must belong to the incident the link was made for.
    who = await caller(Role.OPERATOR)
    clip, other = await make_clip(), await make_clip()
    token = signed(migrated_db, clip, who.id, incident_id=other.incident_id)

    await refused_content(
        api, live_sessions, content_url(clip.id, token), 403, "LINK_INVALID"
    )


@pytest.mark.parametrize(
    "change",
    [{"active": False}, {"role": Role.ADMINISTRATOR}],
    ids=["disabled", "now an administrator"],
)
async def test_a_link_of_a_user_no_longer_allowed(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    change: dict[str, Any],
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    async with live_sessions() as session:
        await session.execute(update(User).where(User.id == who.id).values(**change))
        await session.commit()

    await refused_content(api, live_sessions, link["url"], 403, "FORBIDDEN")


async def test_a_link_of_a_user_who_is_gone(
    api: AsyncClient,
    live_sessions: Sessions,
    migrated_db: Settings,
    make_clip: MakeClip,
) -> None:
    clip = await make_clip()
    token = signed(migrated_db, clip, uuid.uuid4())

    entry = await refused_content(
        api, live_sessions, content_url(clip.id, token), 403, "FORBIDDEN"
    )

    assert entry.actor_id is None


async def test_a_link_to_a_clip_that_is_gone(
    api: AsyncClient,
    live_sessions: Sessions,
    migrated_db: Settings,
    caller: MakeCaller,
    make_clip: MakeClip,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    gone = uuid.uuid4()
    token = signed(migrated_db, clip, who.id, clip_id=gone)

    entry = await refused_content(
        api, live_sessions, content_url(gone, token), 404, "NOT_FOUND"
    )

    assert entry.actor_id == who.id


async def test_a_clip_no_longer_available(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    async with live_sessions() as session:
        await session.execute(
            update(Clip)
            .where(Clip.id == clip.id)
            .values(state=ClipRecordState.UNAVAILABLE)
        )
        await session.commit()

    response = await api.get(link["url"])

    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["details"]) == (
        "CLIP_UNAVAILABLE",
        {"state": "unavailable", "error_code": None},
    )
    [entry] = await entries(live_sessions, "clip.content")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "CLIP_UNAVAILABLE")


async def test_a_link_given_before_the_clip_was_deleted(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
) -> None:
    # Still within its minute when retention deleted the clip (§13.10).
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    async with live_sessions() as session:
        await session.execute(
            update(Clip)
            .where(Clip.id == clip.id)
            .values(
                state=ClipRecordState.DELETED,
                location=None,
                size_bytes=None,
                checksum=None,
            )
        )
        await session.commit()

    response = await api.get(link["url"])

    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["details"]) == (
        "CLIP_UNAVAILABLE",
        {"state": "deleted", "error_code": None},
    )


async def test_a_clip_deleted_while_asked_for_answers_its_state(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    storage: MemoryStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The link passed, then retention deleted the file and the record
    # before the file was read: no fault, the clip is deleted (§13.10).
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)

    async def retention() -> None:
        storage.objects.clear()
        async with live_sessions() as session:
            await session.execute(
                update(Clip)
                .where(Clip.id == clip.id)
                .values(
                    state=ClipRecordState.DELETED,
                    location=None,
                    size_bytes=None,
                    checksum=None,
                )
            )
            await session.commit()

    storage.on_open = retention

    response = await api.get(link["url"])

    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["details"]) == (
        "CLIP_UNAVAILABLE",
        {"state": "deleted", "error_code": None},
    )
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]


async def test_a_missing_file_is_shown_as_unavailable(
    api: AsyncClient,
    caller: MakeCaller,
    make_clip: MakeClip,
    storage: MemoryStorage,
    caplog: pytest.LogCaptureFixture,
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    storage.objects.clear()

    with caplog.at_level(logging.ERROR):
        response = await api.get(link["url"])

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "CLIP_UNAVAILABLE"
    assert f"clip {clip.id} is available but its file is missing" in caplog.text


async def test_a_storage_down_is_a_503(
    api: AsyncClient, caller: MakeCaller, make_clip: MakeClip, storage: MemoryStorage
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip()
    link = await get_link(api, clip, who)
    storage.down = True

    response = await api.get(link["url"])

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "CLIP_STORAGE_UNAVAILABLE"
    assert "MaxRetryError" not in response.text


# Retry (POST /incidents/{id}/clip/retry)


@pytest.mark.parametrize(
    ("state", "error_code"),
    [
        (ClipRecordState.ERROR, "CLIP_STORAGE_UNAVAILABLE"),
        (ClipRecordState.UNAVAILABLE, None),
    ],
)
async def test_the_head_of_security_retries_a_failed_clip(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    state: ClipRecordState,
    error_code: str | None,
) -> None:
    who = await caller(Role.HEAD_OF_SECURITY)
    clip = await make_clip(
        state, error_code=error_code, status=IncidentStatus.CONFIRMED
    )
    before = datetime.now(UTC)

    response = await api.post(
        f"/api/v1/incidents/{clip.incident_id}/clip/retry", headers=who.headers
    )

    assert response.status_code == 202
    assert response.json() == {
        "clip_id": str(clip.id),
        "incident_id": str(clip.incident_id),
        "state": "pending",
    }
    async with live_sessions() as session:
        row = await session.get_one(Clip, clip.id)
        incident = await session.get_one(Incident, clip.incident_id)
        updates = (
            await session.scalars(
                select(Notification.target_role).where(
                    Notification.incident_id == clip.incident_id,
                    Notification.kind == NotificationKind.INCIDENT_UPDATE,
                )
            )
        ).all()
    assert (row.state, row.error_code, row.attempts) == (
        ClipRecordState.PENDING,
        None,
        3,  # still counting
    )
    # Due at once.
    assert row.next_attempt_at is not None
    assert before <= row.next_attempt_at <= datetime.now(UTC)
    assert incident.clip_state is ClipState.PENDING
    # §8.6: the incident's status stays.
    assert incident.status is IncidentStatus.CONFIRMED
    assert sorted(updates) == [Role.HEAD_OF_SECURITY, Role.OPERATOR]
    [entry] = await entries(live_sessions, "clip.retry")
    assert (entry.result, entry.actor_id, entry.object_id) == (
        AuditResult.SUCCESS,
        who.id,
        str(clip.id),
    )
    assert entry.access_context["previous_state"] == state.value
    assert entry.access_context.get("previous_error_code") == error_code


async def test_the_operator_cannot_retry(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, make_clip: MakeClip
) -> None:
    who = await caller(Role.OPERATOR)
    clip = await make_clip(ClipRecordState.ERROR, error_code="CLIP_TOO_LARGE")

    response = await api.post(
        f"/api/v1/incidents/{clip.incident_id}/clip/retry", headers=who.headers
    )

    assert response.status_code == 403
    async with live_sessions() as session:
        row = await session.get_one(Clip, clip.id)
    assert row.state is ClipRecordState.ERROR


@pytest.mark.parametrize(
    "state",
    [ClipRecordState.PENDING, ClipRecordState.AVAILABLE, ClipRecordState.DELETED],
)
async def test_only_a_failed_clip_is_retried(
    api: AsyncClient,
    live_sessions: Sessions,
    caller: MakeCaller,
    make_clip: MakeClip,
    state: ClipRecordState,
) -> None:
    who = await caller(Role.HEAD_OF_SECURITY)
    clip = await make_clip(state)

    response = await api.post(
        f"/api/v1/incidents/{clip.incident_id}/clip/retry", headers=who.headers
    )

    assert response.status_code == 409
    error = response.json()["error"]
    assert (error["code"], error["details"]) == (
        "CLIP_NOT_RETRYABLE",
        {"state": state.value},
    )
    [entry] = await entries(live_sessions, "clip.retry")
    assert (entry.result, entry.reason) == (AuditResult.FAILED, "CLIP_NOT_RETRYABLE")
    async with live_sessions() as session:
        row = await session.get_one(Clip, clip.id)
    assert row.state is state


@pytest.mark.parametrize("what", ["incident", "clip"])
async def test_nothing_to_retry(
    api: AsyncClient, live_sessions: Sessions, caller: MakeCaller, what: str
) -> None:
    who = await caller(Role.HEAD_OF_SECURITY)
    incident_id = (
        uuid.uuid4() if what == "incident" else await no_clip_incident(live_sessions)
    )

    response = await api.post(
        f"/api/v1/incidents/{incident_id}/clip/retry", headers=who.headers
    )

    assert response.status_code == 404
    [entry] = await entries(live_sessions, "clip.retry")
    assert (entry.result, entry.reason) == (AuditResult.DENIED, "NOT_FOUND")
