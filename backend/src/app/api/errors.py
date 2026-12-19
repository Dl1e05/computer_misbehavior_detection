"""One error shape for every API error (SRS §8.11).

    {"error": {"code", "message", "request_id", "details"}}

`message` and `details` never contain input values: a request body may hold a
password, and error responses end up in browser consoles and logs.
"""

import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from sqlalchemy.exc import DBAPIError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.db.errors import describe, is_connection_lost

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"


class ApiError(Exception):
    """Raised by endpoints: becomes {"error": {...}} with this status."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details
        self.headers = headers


def request_id_of(request: Request) -> str | None:
    # Set by the request_id middleware; missing only if it did not run.
    request_id = getattr(request.state, "request_id", None)
    return request_id if isinstance(request_id, str) else None


def _response(
    request: Request,
    status: int,
    code: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        content={
            "error": {
                "code": code,
                "message": message,
                "request_id": request_id_of(request),
                "details": details or {},
            }
        },
    )


# Every handler takes Exception: add_exception_handler may call it with any
# exception, so a narrower type does not fit (mypy).


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, ApiError):
        raise exc
    response = _response(request, exc.status, exc.code, exc.message, exc.details)
    # HTTP requires a 401 to name the way to authenticate (RFC 6750).
    if exc.status == 401:
        response.headers["WWW-Authenticate"] = "Bearer"
    if exc.headers:
        response.headers.update(exc.headers)
    return response


VALIDATION_MESSAGE = "Request is invalid."


def not_found(what: str) -> ApiError:
    """404 for an object that is not there, e.g. not_found("Camera")."""
    return ApiError(404, "NOT_FOUND", f"{what} not found.")


def validation_error(fields: list[str]) -> ApiError:
    """The same 400 as a request that fails validation, for checks done in
    an endpoint (e.g. a cursor only the service can read)."""
    return ApiError(400, "VALIDATION_ERROR", VALIDATION_MESSAGE, {"fields": fields})


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    if not isinstance(exc, RequestValidationError):
        raise exc
    # Field paths only: the input (error["input"]) may be a password.
    fields = sorted(
        {".".join(str(part) for part in error["loc"]) for error in exc.errors()}
    )
    return _response(
        request, 400, "VALIDATION_ERROR", VALIDATION_MESSAGE, {"fields": fields}
    )


_HTTP_CODES = {
    404: ("NOT_FOUND", "Resource not found."),
    405: ("METHOD_NOT_ALLOWED", "Method not allowed."),
}


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    # The router's own 404 and 405. Endpoints raise ApiError instead.
    if not isinstance(exc, StarletteHTTPException):
        raise exc
    code, message = _HTTP_CODES.get(exc.status_code, ("HTTP_ERROR", "Request failed."))
    response = _response(request, exc.status_code, code, message)
    # Keeps e.g. the Allow header of a 405.
    if exc.headers:
        response.headers.update(exc.headers)
    return response


async def _dependency_error(request: Request, exc: Exception) -> JSONResponse:
    # Runs inside the middleware, like the other handlers: the request log
    # gets the 503, and nothing is raised on to the server, which would log
    # the traceback and the SQL error's message with its parameters.
    if not is_connection_lost(exc):
        raise exc  # a bug: the 500 below, with its traceback
    # Not a bug: the database (or another service the request needs) is
    # down. The client may try again (SRS §15 F7, §8.11). Class names only
    # in the log.
    logger.warning(
        "dependency unavailable (%s), request %s", describe(exc), request_id_of(request)
    )
    return _response(
        request,
        503,
        "DEPENDENCY_UNAVAILABLE",
        "A service this request needs is not reachable.",
    )


async def _unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    request_id = request_id_of(request)
    # The traceback goes to the log, never to the client.
    logger.exception("unexpected error, request %s", request_id)
    response = _response(request, 500, "INTERNAL_ERROR", "Internal server error.")
    # Starlette answers this one outside the middleware, so the header is set
    # here.
    if request_id is not None:
        response.headers[REQUEST_ID_HEADER] = request_id
    return response


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(DBAPIError, _dependency_error)
    app.add_exception_handler(OSError, _dependency_error)
    app.add_exception_handler(Exception, _unexpected_error)
