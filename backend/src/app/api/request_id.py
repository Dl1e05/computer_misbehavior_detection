"""A request id for every request: in error bodies, logs and the audit log.

Each request is also logged here, once it is answered (SRS §14.7): method,
path, status, time taken and request id. The time is until the response
starts (its headers): a streamed clip goes on after that, and a failure
while streaming is not in this line. The path only, never the query
string: a clip link carries its signed token there (§13.6). So the
server's own access log, which prints the whole line, is turned off in the
image (Dockerfile: --no-access-log).
"""

import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response

from app.api.errors import REQUEST_ID_HEADER

logger = logging.getLogger(__name__)

# A client's own id is kept only if it is short and plain: it goes into logs
# and the audit log, where a huge value or a line break could fill or fake
# entries.
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,64}")


def new_request_id(sent: str | None) -> str:
    if sent is not None and _SAFE_REQUEST_ID.fullmatch(sent):
        return sent
    return uuid.uuid4().hex


def install_request_id(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = new_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        started = time.perf_counter()
        status = 500  # unless an answer comes
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            logger.info(
                "%s %s %d %.0fms request=%s",
                request.method,
                request.url.path,
                status,
                (time.perf_counter() - started) * 1000,
                request_id,
            )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
