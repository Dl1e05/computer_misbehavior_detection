"""Every request is logged once, without its query string (SRS §14.7)."""

import logging
import re

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient, Response

from app.api.errors import REQUEST_ID_HEADER
from app.api.request_id import install_request_id

LOGGER = "app.api.request_id"


@pytest.fixture
def app() -> FastAPI:
    app = FastAPI()
    install_request_id(app)

    @app.get("/ok")
    async def ok() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/missing", status_code=404)
    async def missing() -> dict[str, str]:
        return {}

    @app.get("/bug")
    async def bug() -> None:
        raise RuntimeError("bug")

    return app


async def get(
    app: FastAPI, url: str, headers: dict[str, str] | None = None
) -> Response:
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.get(url, headers=headers)


def lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == LOGGER]


async def test_a_request_is_logged_with_its_status_time_and_id(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    response = await get(app, "/ok")

    request_id = response.headers[REQUEST_ID_HEADER]
    [line] = lines(caplog)
    assert re.fullmatch(rf"GET /ok 200 \d+ms request={request_id}", line)


async def test_the_status_sent_is_logged(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    await get(app, "/missing")

    [line] = lines(caplog)
    assert line.startswith("GET /missing 404 ")


async def test_the_query_string_is_never_logged(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    # A clip link carries its signed token in the query (§13.6).
    caplog.set_level(logging.INFO, logger=LOGGER)

    await get(app, "/ok?token=v1.secret-token.sig")

    [line] = lines(caplog)
    assert line.startswith("GET /ok 200 ")
    assert "secret-token" not in caplog.text


async def test_a_request_that_failed_is_logged_as_500(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    await get(app, "/bug")

    [line] = lines(caplog)
    assert line.startswith("GET /bug 500 ")


async def test_the_clients_request_id_is_logged(
    app: FastAPI, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=LOGGER)

    await get(app, "/ok", headers={REQUEST_ID_HEADER: "client-id-1"})

    [line] = lines(caplog)
    assert line.endswith(" request=client-id-1")
