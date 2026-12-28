"""Default deny (SRS §14.2): every API route is checked on purpose.

A route must be public on purpose, open to any logged-in user on purpose, or
have a permission check. A route that forgets its check fails here, instead
of being open to every role.
"""

import json
import re
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, APIWebSocketRoute, iter_route_contexts
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import (
    CurrentUser,
    RequirePermission,
    get_clip_storage,
    require,
    require_ml_service,
)
from app.api.v1.clips import checked_link
from app.auth.permissions import Permission, permissions_of
from app.db.models import User
from app.db.session import get_session
from app.domain.incident import Role
from app.main import create_app

PREFIX = "/api/v1"

# No login at all (SRS §8.2, §8.10).
PUBLIC = {
    ("POST", "/api/v1/auth/login"),
    ("GET", "/api/v1/health/live"),
    ("GET", "/api/v1/health/ready"),
}
# Any logged-in user, whatever the role (SRS §10 row 1).
ANY_USER = {
    ("POST", "/api/v1/auth/logout"),
    ("GET", "/api/v1/auth/me"),
}
# The ML service, never a user (SVC-ML, SRS §8.3).
SERVICE = {
    ("GET", "/api/v1/ml/cameras-zones"),
    ("GET", "/api/v1/ml/decisions"),
}
# A signed link instead of a login: a video element sends no header (§13.6).
SIGNED_LINK = {
    ("GET", "/api/v1/clips/{clip_id}/content"),
}


def _calls(dependant: Dependant) -> list[object]:
    """Every dependency a route uses, also the ones of its dependencies."""
    calls: list[object] = []
    for dependency in dependant.dependencies:
        calls.append(dependency.call)
        calls.extend(_calls(dependency))
    return calls


def routes(app: FastAPI) -> dict[tuple[str, str], list[object]]:
    """(method, full path) -> dependencies of every API route.

    iter_route_contexts also walks included routers: since FastAPI 0.162
    app.routes keeps them nested instead of copying them up. A permission
    check put on a router instead of a route would not be seen here, which
    fails the test (the safe side) rather than passing it.
    """
    found: dict[tuple[str, str], list[object]] = {}
    for context in iter_route_contexts(app.routes):
        route = context.original_route
        path = context.path or ""
        if isinstance(route, APIRoute) and path.startswith(PREFIX):
            for method in route.methods or set():
                found[(method, path)] = _calls(route.dependant)
    return found


def unchecked(app: FastAPI) -> set[tuple[str, str]]:
    return {
        key
        for key, calls in routes(app).items()
        if key not in PUBLIC | ANY_USER
        and not any(isinstance(call, RequirePermission) for call in calls)
        and not (key in SERVICE and require_ml_service in calls)
        and not (key in SIGNED_LINK and checked_link in calls)
    }


def service_routes(app: FastAPI) -> set[tuple[str, str]]:
    return {key for key, calls in routes(app).items() if require_ml_service in calls}


def test_every_api_route_has_a_permission_check() -> None:
    assert unchecked(create_app()) == set()


def test_the_lists_name_only_routes_that_exist() -> None:
    # A renamed route must not leave a stale entry open in these lists.
    assert PUBLIC | ANY_USER | SERVICE | SIGNED_LINK <= set(routes(create_app()))


def test_service_routes_are_exactly_the_listed_ones() -> None:
    # The service token opens only what is listed; a user route given it by
    # mistake (or a new service route) fails here until decided on purpose.
    assert service_routes(create_app()) == SERVICE


# WebSockets cannot use require(): the token comes as the first message (not
# in the URL), so each one checks it itself and is listed here on purpose.
SELF_CHECKED_WEBSOCKETS = {"/api/v1/realtime"}


def websocket_paths(app: FastAPI) -> set[str]:
    return {
        context.path or ""
        for context in iter_route_contexts(app.routes)
        if isinstance(context.original_route, APIWebSocketRoute)
    }


def test_every_websocket_is_listed_on_purpose() -> None:
    # A new WebSocket fails here until someone decides how it checks logins.
    assert websocket_paths(create_app()) == SELF_CHECKED_WEBSOCKETS


def test_a_forgotten_check_is_found() -> None:
    # The test above must really catch the mistake it is there for.
    app = create_app()

    async def forgot(user: CurrentUser) -> None:
        return None

    async def checked(
        user: Annotated[User, Depends(require(Permission.INCIDENTS_VIEW))],
    ) -> None:
        return None

    app.add_api_route(f"{PREFIX}/forgot", forgot)
    app.add_api_route(f"{PREFIX}/checked", checked)

    assert unchecked(app) == {("GET", f"{PREFIX}/forgot")}


def test_schema_names_are_not_mangled() -> None:
    # Two response models with the same name get names like
    # "app__api__v1__cameras__CameraOut", and so do the frontend's types
    # generated from them. Each model name must be unique.
    names = create_app().openapi()["components"]["schemas"]
    assert [name for name in names if "__" in name] == []


# Without a login (SRS §14.1, BE-FR-69)

NEEDS_LOGIN = sorted(set(routes(create_app())) - PUBLIC)


def filled(path: str) -> str:
    """The path with an ID in every {parameter}."""
    return re.sub(r"\{[^}]+\}", str(uuid.uuid4()), path)


class Untouchable:
    """A clip storage that fails if a refused request gets as far as it."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"clip storage used before the login check: {name}")


@pytest.fixture
async def anonymous(db_session: AsyncSession) -> AsyncIterator[AsyncClient]:
    app = create_app()

    async def test_session() -> AsyncIterator[AsyncSession]:
        yield db_session

    app.dependency_overrides[get_session] = test_session
    app.dependency_overrides[get_clip_storage] = Untouchable
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


@pytest.mark.acceptance("T-SEC-02")
@pytest.mark.parametrize(("method", "path"), NEEDS_LOGIN)
async def test_every_route_but_the_public_ones_needs_a_login(
    anonymous: AsyncClient, method: str, path: str
) -> None:
    # Users, the ML service and clip links alike: nothing without credentials.
    body: dict[str, Any] | None = {} if method in ("POST", "PUT", "PATCH") else None
    response = await anonymous.request(method, filled(path), json=body)

    assert response.status_code == 401, response.text
    assert response.headers["WWW-Authenticate"] == "Bearer"


def test_the_public_routes_are_login_and_health_only() -> None:
    # T-SEC-02 allows login and liveness; readiness is public too (§8.10).
    assert {path for _, path in PUBLIC} == {
        f"{PREFIX}/auth/login",
        f"{PREFIX}/health/live",
        f"{PREFIX}/health/ready",
    }


# Identification data never reaches the administrator (BE-FR-71)

IDENTIFICATION_FIELDS = re.compile(r"candidate|score|identification")


def identification_routes(app: FastAPI) -> set[tuple[str, str]]:
    """Routes whose answer can hold a candidate, a score or an
    identification state: any schema with such a field, followed through
    the schemas that hold it."""
    schemas = app.openapi()["components"]["schemas"]

    def refs(part: object) -> set[str]:
        return set(re.findall(r"#/components/schemas/([\w.-]+)", json.dumps(part)))

    holding = {
        name
        for name, schema in schemas.items()
        if any(
            IDENTIFICATION_FIELDS.search(field)
            for field in schema.get("properties", {})
        )
    }
    grown = True
    while grown:
        more = {n for n, schema in schemas.items() if refs(schema) & holding} - holding
        holding |= more
        grown = bool(more)
    return {
        (method.upper(), path)
        for path, operations in app.openapi()["paths"].items()
        for method, operation in operations.items()
        if refs(operation.get("responses", {})) & holding
    }


def opened_by(app: FastAPI, key: tuple[str, str]) -> set[Permission]:
    return {
        permission
        for call in routes(app)[key]
        if isinstance(call, RequirePermission)
        for permission in call.permissions
    }


@pytest.mark.acceptance("T-AC-03", "T-AC-01")
def test_no_administrator_route_gives_identification_data() -> None:
    app = create_app()
    found = identification_routes(app)
    # The check sees what it must: the candidate, the card, the decisions.
    assert {
        (
            "GET",
            f"{PREFIX}/incidents/{{incident_id}}/participants/{{participant_id}}/identification",
        ),
        ("GET", f"{PREFIX}/incidents/{{incident_id}}"),
        ("POST", f"{PREFIX}/identifications/{{identification_id}}/confirm"),
    } <= found
    administrator = set(permissions_of(Role.ADMINISTRATOR))
    for key in found:
        assert key not in PUBLIC | ANY_USER | SERVICE | SIGNED_LINK, key
        permissions = opened_by(app, key)
        assert permissions, key
        assert not permissions & administrator, key
