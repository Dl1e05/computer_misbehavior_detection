"""Default deny (SRS §14.2): every API route is checked on purpose.

A route must be public on purpose, open to any logged-in user on purpose, or
have a permission check. A route that forgets its check fails here, instead
of being open to every role.
"""

from typing import Annotated

from fastapi import Depends, FastAPI
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute, APIWebSocketRoute, iter_route_contexts

from app.api.deps import CurrentUser, RequirePermission, require, require_ml_service
from app.api.v1.clips import checked_link
from app.auth.permissions import Permission
from app.db.models import User
from app.main import create_app

PREFIX = "/api/v1"

# No login at all (SRS §8.2, §8.10).
PUBLIC = {
    ("POST", "/api/v1/auth/login"),
    ("GET", "/api/v1/health/live"),
    ("GET", "/api/v1/health/ready"),
    # Landing payments: the pricing page is public, and Stripe signs its
    # webhook instead of logging in.
    ("POST", "/api/v1/billing/checkout"),
    ("GET", "/api/v1/billing/checkout/{checkout_id}"),
    ("POST", "/api/v1/billing/stripe/webhook"),
    # The landing's AI assistant, rate-limited per address.
    ("POST", "/api/v1/assistant/chat"),
}
# Any logged-in user, whatever the role (SRS §10 row 1).
ANY_USER = {
    ("POST", "/api/v1/auth/logout"),
    ("GET", "/api/v1/auth/me"),
}
# The ML service, never a user (SVC-ML, SRS §8.3).
SERVICE = {
    ("GET", "/api/v1/ml/cameras-zones"),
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
