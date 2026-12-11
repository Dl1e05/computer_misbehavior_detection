"""The assistant reading the system through BE's own API, in process.

Requests go through the real routes (httpx.ASGITransport, no network), so
the same permission checks and audit apply as for any user. Endpoints that
need a login are read as ASSISTANT_LOGIN: the assistant logs in like a
person, keeps the token in memory and logs in again when it expires.
"""

import asyncio
import logging

import httpx
from starlette.types import ASGIApp

from app.services.assistant import BackendAnswer, BackendUnavailable

logger = logging.getLogger(__name__)

LOGIN_PATH = "/api/v1/auth/login"


class InProcessBackend:
    def __init__(self, app: ASGIApp, login: str | None, password: str | None) -> None:
        # raise_app_exceptions=False: a failing route is a 500 for the model
        # to report, not a crash of the chat request.
        self._transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        self._login = login
        self._password = password
        self._token: str | None = None
        # One login at a time: two chats at once must not both log in.
        self._lock = asyncio.Lock()

    async def get(
        self, path: str, params: dict[str, str], *, login: bool
    ) -> BackendAnswer:
        async with httpx.AsyncClient(
            transport=self._transport, base_url="http://backend"
        ) as http:
            if not login:
                response = await http.get(path, params=params)
                return BackendAnswer(response.status_code, response.text)
            token = await self._token_for(http, stale=None)
            response = await http.get(path, params=params, headers=_bearer(token))
            if response.status_code == 401:
                # The session ended (expired, or revoked): one new login.
                token = await self._token_for(http, stale=token)
                response = await http.get(path, params=params, headers=_bearer(token))
            return BackendAnswer(response.status_code, response.text)

    async def _token_for(self, http: httpx.AsyncClient, stale: str | None) -> str:
        """The current token, logging in when there is none or it is stale."""
        if self._login is None or self._password is None:
            raise BackendUnavailable(
                "Учетная запись помощника не настроена: доступны только "
                "health_live и health_ready."
            )
        async with self._lock:
            if self._token is not None and self._token != stale:
                return self._token
            response = await http.post(
                LOGIN_PATH, json={"login": self._login, "password": self._password}
            )
            if response.status_code != 200:
                self._token = None
                logger.warning(
                    "assistant login as %r failed: %s",
                    self._login,
                    response.status_code,
                )
                raise BackendUnavailable("Помощник не смог войти в систему.")
            token = response.json().get("token")
            if not isinstance(token, str):
                raise BackendUnavailable("Помощник не смог войти в систему.")
            self._token = token
            return token


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}
