"""Rate limits (SRS §14.8): the bucket, then login, identification and
refused clip links through the app."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.requests import Request

from app.api.errors import ApiError
from app.api.rate_limits import RateLimit, RateLimits, check
from app.archive.links import ClipLink, sign
from app.archive.storage import ClipStorage
from app.auth.passwords import hash_password
from app.config import Settings
from app.db.models import AuditEntry, Camera, Clip, Incident, User
from app.domain.camera import CameraSourceType
from app.domain.incident import (
    ClipRecordState,
    ClipState,
    IncidentStatus,
    IncidentType,
    Role,
    Severity,
)
from app.main import create_app

Sessions = async_sessionmaker[AsyncSession]
PASSWORD = "correct-horse-battery"


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


# The bucket


def test_up_to_the_limit_at_once_then_a_wait() -> None:
    clock = Clock()
    limit = RateLimit(3, clock=clock)

    for _ in range(3):
        assert limit.wait("a") is None
        limit.hit("a")

    # One more every 60/3 = 20 s.
    assert limit.wait("a") == pytest.approx(20.0)


def test_refills_evenly() -> None:
    clock = Clock()
    limit = RateLimit(3, clock=clock)
    for _ in range(3):
        limit.hit("a")

    clock.now += 15
    assert limit.wait("a") == pytest.approx(5.0)
    # Asking again adds nothing: the same 15 s are not counted twice.
    assert limit.wait("a") == pytest.approx(5.0)
    clock.now += 5
    assert limit.wait("a") is None


def test_keys_are_counted_apart() -> None:
    limit = RateLimit(1, clock=Clock())
    limit.hit("a")

    assert limit.wait("a") is not None
    assert limit.wait("b") is None


def test_a_long_pause_saves_up_no_more_than_the_limit() -> None:
    clock = Clock()
    limit = RateLimit(2, clock=clock)
    limit.hit("a")
    clock.now += 3600

    limit.hit("a")
    limit.hit("a")

    assert limit.wait("a") is not None


def test_hits_past_the_limit_do_not_push_the_wait_further() -> None:
    # Refused requests are not let through, so they must not lock the key
    # out longer and longer.
    limit = RateLimit(1, clock=Clock())
    for _ in range(5):
        limit.hit("a")

    assert limit.wait("a") == pytest.approx(60.0)


def test_the_longest_unused_key_is_forgotten_first() -> None:
    limit = RateLimit(1, clock=Clock(), max_keys=2)
    limit.hit("old")
    limit.hit("used")
    limit.wait("old")  # "old" used again: now "used" is the oldest

    limit.hit("new")

    assert limit.wait("old") is not None
    assert limit.wait("new") is not None
    # Forgotten: starts full again.
    assert limit.wait("used") is None


def test_check_lets_through_when_nothing_waits() -> None:
    check(_request(), "login", None, None)


@pytest.mark.parametrize(
    ("waits", "seconds"),
    [((0.2,), 1), ((1.0,), 1), ((2.2, None), 3), ((None, 3.2, 7.9), 8)],
)
def test_check_answers_429_with_the_longest_wait(
    waits: tuple[float | None, ...], seconds: int
) -> None:
    with pytest.raises(ApiError) as refused:
        check(_request(), "login", *waits)

    error = refused.value
    assert (error.status, error.code) == (429, "RATE_LIMITED")
    assert error.details == {"retry_after": seconds}
    assert error.headers == {"Retry-After": str(seconds)}


def test_limits_come_from_the_settings(db_settings: Settings) -> None:
    settings = db_settings.model_copy(
        update={
            "rate_limit_login_per_address": 1,
            "rate_limit_login_per_name": 2,
            "rate_limit_identification_per_user": 3,
            "rate_limit_clip_refusals_per_address": 4,
        }
    )

    limits = RateLimits.from_settings(settings)

    assert limits.login_per_address.capacity == 1
    assert limits.login_per_name.capacity == 2
    assert limits.identification_per_user.capacity == 3
    assert limits.clip_refusals_per_address.capacity == 4


def _request() -> Request:
    return Request({"type": "http", "headers": [], "state": {}})


# Through the app


def limits(
    *, address: int = 100, name: int = 100, user: int = 100, refusals: int = 100
) -> RateLimits:
    return RateLimits(
        login_per_address=RateLimit(address),
        login_per_name=RateLimit(name),
        identification_per_user=RateLimit(user),
        clip_refusals_per_address=RateLimit(refusals),
    )


class NoFiles(ClipStorage):
    def __init__(self) -> None:
        super().__init__(host="unused", port=1, access_key="key", secret_key="secret")

    async def size_of(self, key: str) -> int | None:
        return None


@pytest.fixture
def app(live_sessions: Sessions) -> FastAPI:
    app = create_app()
    app.state.session_factory = live_sessions  # what the app's startup does
    app.state.clip_storage = NoFiles()
    return app


Client = Callable[[str], AsyncClient]


@pytest.fixture
async def client_from(app: FastAPI) -> AsyncIterator[Client]:
    """A client calling from the given address."""
    clients: list[AsyncClient] = []

    def make(address: str) -> AsyncClient:
        client = AsyncClient(
            transport=ASGITransport(app=app, client=(address, 50000)),
            base_url="http://test",
        )
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


async def add_user(sessions: Sessions, role: Role = Role.OPERATOR) -> User:
    async with sessions() as session:
        user = User(
            login=f"user-{uuid.uuid4().hex[:6]}",
            password_hash=hash_password(PASSWORD),
            role=role,
        )
        session.add(user)
        await session.commit()
        return user


async def audit_count(sessions: Sessions) -> int:
    async with sessions() as session:
        return await session.scalar(select(func.count()).select_from(AuditEntry)) or 0


async def log_in(client: AsyncClient, login: str, password: str = PASSWORD) -> Any:
    return await client.post(
        "/api/v1/auth/login", json={"login": login, "password": password}
    )


async def test_logins_from_one_address_are_limited(
    app: FastAPI, client_from: Client, live_sessions: Sessions
) -> None:
    app.state.rate_limits = limits(address=2)
    office = client_from("10.0.0.1")
    first, second = await add_user(live_sessions), await add_user(live_sessions)

    assert (await log_in(office, first.login)).status_code == 200
    assert (await log_in(office, second.login, "wrong-password")).status_code == 401
    before = await audit_count(live_sessions)
    refused = await log_in(office, first.login)

    assert refused.status_code == 429
    assert refused.json()["error"]["code"] == "RATE_LIMITED"
    assert refused.headers["Retry-After"] == "30"
    # Refused before the password: no audit entry, no failed login counted.
    assert await audit_count(live_sessions) == before
    async with live_sessions() as session:
        assert (await session.get_one(User, second.id)).failed_logins == 1
    # Another address is not held up.
    assert (await log_in(client_from("10.0.0.2"), first.login)).status_code == 200


async def test_logins_to_one_name_are_limited_across_addresses(
    app: FastAPI, client_from: Client, live_sessions: Sessions
) -> None:
    app.state.rate_limits = limits(name=2)
    user = await add_user(live_sessions)
    other = await add_user(live_sessions)

    await log_in(client_from("10.0.0.1"), user.login, "wrong-password")
    await log_in(client_from("10.0.0.2"), user.login.upper(), "wrong-password")
    refused = await log_in(client_from("10.0.0.3"), user.login)

    # The name in another case is the same name.
    assert refused.status_code == 429
    assert (await log_in(client_from("10.0.0.3"), other.login)).status_code == 200


async def test_identification_calls_are_limited_per_user(
    app: FastAPI,
    client_from: Client,
    live_sessions: Sessions,
    live_headers_for: Any,
) -> None:
    app.state.rate_limits = limits(user=1)
    client = client_from("10.0.0.1")
    head = await live_headers_for(Role.HEAD_OF_SECURITY)
    other_head = await live_headers_for(Role.HEAD_OF_SECURITY)
    url = f"/api/v1/incidents/{uuid.uuid4()}/identifications"

    first = await client.get(url, headers=head)
    second = await client.get(url, headers=head)

    assert first.status_code == 404
    assert second.status_code == 429
    assert (await client.get(url, headers=other_head)).status_code == 404


async def test_a_call_without_the_permission_is_denied_not_limited(
    app: FastAPI, client_from: Client, live_headers_for: Any
) -> None:
    # The permission is checked first: the denial is still audited (403).
    app.state.rate_limits = limits(user=1)
    client = client_from("10.0.0.1")
    operator = await live_headers_for(Role.OPERATOR)
    url = f"/api/v1/incidents/{uuid.uuid4()}/identifications"

    answers = [(await client.get(url, headers=operator)).status_code for _ in "ab"]

    assert answers == [403, 403]


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/incidents/{id}/participants/{id}/identification",
        "/api/v1/incidents/{id}/identifications",
    ],
)
async def test_every_identification_view_is_limited(
    app: FastAPI, client_from: Client, live_headers_for: Any, path: str
) -> None:
    app.state.rate_limits = limits(user=1)
    client = client_from("10.0.0.1")
    head = await live_headers_for(Role.HEAD_OF_SECURITY)
    url = path.format(id=uuid.uuid4())

    await client.get(url, headers=head)

    assert (await client.get(url, headers=head)).status_code == 429


@pytest.mark.parametrize("decision", ["confirm", "reject"])
async def test_every_identification_decision_is_limited(
    app: FastAPI, client_from: Client, live_headers_for: Any, decision: str
) -> None:
    app.state.rate_limits = limits(user=1)
    client = client_from("10.0.0.1")
    head = await live_headers_for(Role.HEAD_OF_SECURITY)
    url = f"/api/v1/identifications/{uuid.uuid4()}/{decision}"
    body = {"candidate_id": str(uuid.uuid4())}

    await client.post(url, headers=head, json=body)

    assert (await client.post(url, headers=head, json=body)).status_code == 429


async def test_refused_clip_links_are_limited_per_address(
    app: FastAPI, client_from: Client, live_sessions: Sessions
) -> None:
    app.state.rate_limits = limits(refusals=2)
    stranger = client_from("203.0.113.7")
    url = f"/api/v1/clips/{uuid.uuid4()}/content"

    answers = [(await stranger.get(url)).status_code for _ in "ab"]
    audited = await audit_count(live_sessions)
    refused = await stranger.get(f"{url}?token=v1.x.y")

    assert answers == [401, 401]
    assert refused.status_code == 429
    # Past the limit nothing more reaches the audit.
    assert await audit_count(live_sessions) == audited
    assert (await client_from("203.0.113.8").get(url)).status_code == 401


async def test_refusals_sent_at_once_are_limited_too(
    app: FastAPI, client_from: Client, live_sessions: Sessions
) -> None:
    # Many bad links at once must not all reach the audit before the
    # first refusal is counted.
    app.state.rate_limits = limits(refusals=2)
    stranger = client_from("203.0.113.7")
    url = f"/api/v1/clips/{uuid.uuid4()}/content"
    audited = await audit_count(live_sessions)

    answers = await asyncio.gather(*(stranger.get(url) for _ in range(8)))

    assert sorted(a.status_code for a in answers) == [401] * 2 + [429] * 6
    assert await audit_count(live_sessions) == audited + 2


async def good_link_url(sessions: Sessions, settings: Settings) -> str:
    user = await add_user(sessions)
    clip = await add_available_clip(sessions)
    token = sign(
        ClipLink(
            clip_id=clip.id,
            incident_id=clip.incident_id,
            user_id=user.id,
            expires_at=datetime.now(UTC) + timedelta(minutes=1),
        ),
        settings.clip_link_signing_key.get_secret_value(),
    )
    return f"/api/v1/clips/{clip.id}/content?token={token}"


async def test_a_good_link_is_never_counted(
    app: FastAPI,
    client_from: Client,
    live_sessions: Sessions,
    migrated_db: Settings,
) -> None:
    # A player asks many times for one link (byte ranges).
    app.state.rate_limits = limits(refusals=1)
    player = client_from("10.0.0.1")
    url = await good_link_url(live_sessions, migrated_db)

    answers = [(await player.get(url)).status_code for _ in range(3)]

    # Past the link check every time; the stand-in storage has no file.
    assert answers == [409, 409, 409]


async def test_a_good_link_plays_from_a_limited_address(
    app: FastAPI,
    client_from: Client,
    live_sessions: Sessions,
    migrated_db: Settings,
) -> None:
    # One office address: someone's old links used up its refusals; a
    # colleague's valid link still plays.
    app.state.rate_limits = limits(refusals=1)
    office = client_from("10.0.0.1")
    old = f"/api/v1/clips/{uuid.uuid4()}/content"
    refused = [(await office.get(old)).status_code for _ in "ab"]
    url = await good_link_url(live_sessions, migrated_db)

    assert refused == [401, 429]
    assert (await office.get(url)).status_code == 409


async def add_available_clip(sessions: Sessions) -> Clip:
    end = datetime.now(UTC) - timedelta(minutes=5)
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
            status=IncidentStatus.CONFIRMED,
            camera_id=camera.id,
            occurred_at=end,
            created_received_at=end,
            model_version="fall-1.0",
            clip_state=ClipState.AVAILABLE,
        )
        session.add(incident)
        await session.flush()
        clip = Clip(
            incident_id=incident.id,
            start_at=end - timedelta(seconds=10),
            end_at=end,
            state=ClipRecordState.AVAILABLE,
            location=f"incidents/{incident.id}/clips/x-1.mp4",
            size_bytes=5,
            checksum="sha256:" + "a" * 64,
        )
        session.add(clip)
        await session.commit()
        return clip
