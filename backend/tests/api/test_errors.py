"""The error shape and request id every endpoint shares (SRS §8.11).

No database: ASGITransport does not run the app's startup.
"""

import logging
from collections.abc import AsyncIterator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel
from sqlalchemy.exc import DBAPIError, OperationalError

from app.api.errors import ApiError
from app.main import create_app

SECRET = "hunter2-very-secret"


class Credentials(BaseModel):
    login: str
    password: str


class Canceled(Exception):
    sqlstate = "57014"  # query_canceled: a statement_timeout, not an outage


def build_app() -> FastAPI:
    app = create_app()

    # Test-only routes, one per kind of error.
    async def boom() -> None:
        raise RuntimeError(f"internal detail {SECRET}")

    async def refused() -> None:
        raise ApiError(409, "STATUS_CHANGED", "Status has changed.", {"now": "NEW"})

    async def database_down() -> None:
        # As SQLAlchemy raises a lost connection; the statement holds input.
        statement = "UPDATE x SET y = :y"  # the parameters hold the input
        raise OperationalError(statement, {"y": SECRET}, Exception(SECRET))

    async def connection_refused() -> None:
        raise ConnectionRefusedError(f"connect to {SECRET}")

    async def needs_body(body: Credentials) -> dict[str, str]:
        return {"login": body.login}

    async def missing_file() -> None:
        raise FileNotFoundError(f"/clips/{SECRET}")

    async def statement_timeout() -> None:
        raise DBAPIError("SELECT 1", {}, Canceled(SECRET))

    app.add_api_route("/test/boom", boom)
    app.add_api_route("/test/refused", refused)
    app.add_api_route("/test/database-down", database_down, methods=["POST"])
    app.add_api_route("/test/refused-connection", connection_refused)
    app.add_api_route("/test/body", needs_body, methods=["POST"])
    app.add_api_route("/test/missing-file", missing_file)
    app.add_api_route("/test/statement-timeout", statement_timeout)
    return app


@pytest.fixture
async def client() -> AsyncIterator[AsyncClient]:
    # raise_app_exceptions=False: get the 500 response, not the exception.
    transport = ASGITransport(app=build_app(), raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def error_of(body: dict[str, Any]) -> dict[str, Any]:
    assert set(body) == {"error"}
    error: dict[str, Any] = body["error"]
    assert set(error) == {"code", "message", "request_id", "details"}
    return error


async def test_api_error_keeps_its_status_and_code(client: AsyncClient) -> None:
    response = await client.get("/test/refused")

    assert response.status_code == 409
    error = error_of(response.json())
    assert error["code"] == "STATUS_CHANGED"
    assert error["message"] == "Status has changed."
    assert error["details"] == {"now": "NEW"}


async def test_unknown_path_is_not_found(client: AsyncClient) -> None:
    response = await client.get("/api/v1/nothing-here")

    assert response.status_code == 404
    assert error_of(response.json())["code"] == "NOT_FOUND"


async def test_wrong_method_is_refused(client: AsyncClient) -> None:
    response = await client.delete("/test/refused")

    assert response.status_code == 405
    assert error_of(response.json())["code"] == "METHOD_NOT_ALLOWED"
    assert response.headers["Allow"] == "GET"


async def test_invalid_body_names_fields_but_not_values(client: AsyncClient) -> None:
    # Pydantic would answer 422 and echo the input; we answer 400 without it.
    response = await client.post("/test/body", json={"login": 7, "password": [SECRET]})

    assert response.status_code == 400
    error = error_of(response.json())
    assert error["code"] == "VALIDATION_ERROR"
    assert error["details"] == {"fields": ["body.login", "body.password"]}
    assert SECRET not in response.text


async def test_body_that_is_not_json_is_a_validation_error(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/test/body",
        content=b'{"password": "' + SECRET.encode(),
        headers={"Content-Type": "application/json"},
    )

    assert response.status_code == 400
    assert error_of(response.json())["code"] == "VALIDATION_ERROR"
    assert SECRET not in response.text


async def test_crash_is_an_internal_error_without_its_detail(
    client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR, logger="app.api.errors"):
        response = await client.get("/test/boom")

    assert response.status_code == 500
    error = error_of(response.json())
    assert error["code"] == "INTERNAL_ERROR"
    assert SECRET not in response.text
    # The detail is in the log, with the request id to find it.
    assert SECRET in caplog.text
    assert error["request_id"] in caplog.text


@pytest.mark.acceptance("T-RES-06")
@pytest.mark.parametrize(
    ("method", "path"),
    [("POST", "/test/database-down"), ("GET", "/test/refused-connection")],
)
async def test_a_dependency_down_is_a_503_not_a_crash(
    client: AsyncClient, caplog: pytest.LogCaptureFixture, method: str, path: str
) -> None:
    # SRS §15 F7: the database down is no bug; the client may try again.
    # raise_app_exceptions=True: an error raised on to the server (which logs
    # its traceback and message) would fail the request here.
    transport = ASGITransport(app=build_app(), raise_app_exceptions=True)
    async with AsyncClient(transport=transport, base_url="http://test") as strict:
        with caplog.at_level(logging.DEBUG):
            response = await strict.request(method, path)

    assert response.status_code == 503
    error = error_of(response.json())
    assert error["code"] == "DEPENDENCY_UNAVAILABLE"
    assert response.headers["X-Request-ID"] == error["request_id"]
    # Neither the statement nor the address reaches the client or any log.
    assert SECRET not in response.text
    assert SECRET not in caplog.text
    assert "Traceback" not in caplog.text
    assert error["request_id"] in caplog.text
    # The request log (T-RES-06's evidence, `latency api`) has the 503.
    assert f"{method} {path} 503 " in caplog.text


@pytest.mark.parametrize("path", ["/test/missing-file", "/test/statement-timeout"])
async def test_a_bug_that_looks_like_an_outage_stays_a_500(
    client: AsyncClient, caplog: pytest.LogCaptureFixture, path: str
) -> None:
    # A missing file or a timed-out statement is no service down: retrying
    # would not help, and the traceback must reach the log.
    with caplog.at_level(logging.INFO):
        response = await client.get(path)

    assert response.status_code == 500
    assert error_of(response.json())["code"] == "INTERNAL_ERROR"
    assert "Traceback" in caplog.text
    assert f"GET {path} 500 " in caplog.text


@pytest.mark.parametrize("path", ["/test/refused", "/nothing", "/test/boom"])
async def test_request_id_is_in_the_body_and_the_header(
    client: AsyncClient, path: str
) -> None:
    response = await client.get(path)

    request_id = error_of(response.json())["request_id"]
    assert request_id
    assert response.headers["X-Request-ID"] == request_id


async def test_every_request_gets_its_own_id(client: AsyncClient) -> None:
    first = await client.get("/test/refused")
    second = await client.get("/test/refused")
    assert first.headers["X-Request-ID"] != second.headers["X-Request-ID"]


async def test_plain_request_id_from_the_client_is_kept(client: AsyncClient) -> None:
    response = await client.get(
        "/test/refused", headers={"X-Request-ID": "frontend-42.a_b"}
    )

    assert response.headers["X-Request-ID"] == "frontend-42.a_b"
    assert error_of(response.json())["request_id"] == "frontend-42.a_b"


@pytest.mark.parametrize(
    "sent",
    [
        pytest.param("x" * 65, id="too long"),
        pytest.param("two words", id="space"),
        pytest.param("a\tb", id="tab"),
        pytest.param("", id="empty"),
    ],
)
async def test_unsafe_request_id_from_the_client_is_replaced(
    client: AsyncClient, sent: str
) -> None:
    response = await client.get("/test/refused", headers={"X-Request-ID": sent})

    request_id = response.headers["X-Request-ID"]
    assert request_id != sent
    assert len(request_id) == 32  # a new uuid4 hex
