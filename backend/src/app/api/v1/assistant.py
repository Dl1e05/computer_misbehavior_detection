"""The landing's AI assistant (landing/assistant-widget.js): public, no login.

Every question costs a paid DeepSeek call, so each address gets a limited
number per window. Behind the gateway the address is the visitor's only if
the API trusts the proxy's forwarded headers (uvicorn --proxy-headers and
--forwarded-allow-ips): otherwise all visitors share the gateway's one.
"""

import time
from collections import deque
from collections.abc import Callable
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field

from app.api.deps import SettingsDep
from app.api.errors import ApiError
from app.services.assistant import (
    Action,
    AssistantProviderError,
    BackendReader,
    ChatMessage,
    ChatModel,
    Page,
    chat,
)
from app.services.assistant_backend import InProcessBackend
from app.services.deepseek import DeepSeekChat

router = APIRouter(prefix="/assistant", tags=["assistant"])

RATE_LIMIT = 30  # questions per address ...
RATE_WINDOW_SECONDS = 600.0  # ... in this window


class RateLimiter:
    """At most `limit` hits per key in a sliding window, in this process."""

    def __init__(
        self,
        limit: int,
        window: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._limit = limit
        self._window = window
        self._clock = clock
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str) -> bool:
        now = self._clock()
        hits = self._hits.setdefault(key, deque())
        while hits and now - hits[0] >= self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True

    def forget_idle(self) -> None:
        """Drops addresses with no hit in the window, so the map stays small."""
        now = self._clock()
        for key in [k for k, v in self._hits.items() if now - v[-1] >= self._window]:
            del self._hits[key]

    def __len__(self) -> int:
        return len(self._hits)


# Clean up after this many addresses; enough to never matter for a landing.
FORGET_IDLE_AFTER = 10_000


def rate_limiter(request: Request) -> RateLimiter:
    state = request.app.state
    if not hasattr(state, "assistant_limiter"):
        state.assistant_limiter = RateLimiter(RATE_LIMIT, RATE_WINDOW_SECONDS)
    limiter: RateLimiter = state.assistant_limiter
    return limiter


def chat_model(settings: SettingsDep) -> ChatModel:
    if settings.deepseek_api_key is None:
        raise ApiError(
            503, "ASSISTANT_NOT_CONFIGURED", "The assistant is not configured."
        )
    return DeepSeekChat(
        settings.deepseek_api_key.get_secret_value(),
        str(settings.deepseek_base_url),
        settings.deepseek_model,
    )


def backend_reader(request: Request, settings: SettingsDep) -> BackendReader:
    # One per app: it keeps the assistant's login between questions.
    state = request.app.state
    if not hasattr(state, "assistant_backend"):
        password = settings.assistant_password
        state.assistant_backend = InProcessBackend(
            request.app,
            settings.assistant_login,
            password.get_secret_value() if password is not None else None,
        )
    reader: BackendReader = state.assistant_backend
    return reader


class ChatMessageIn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatIn(BaseModel):
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=40)
    # The page the visitor is on, for the model's answer.
    page: Page = "index.html"


class ChatOut(BaseModel):
    reply: str
    # Done by the widget on the page, in this order.
    actions: list[Annotated[Action, Field(discriminator="type")]]


@router.post("/chat")
async def assistant_chat(
    body: ChatIn,
    request: Request,
    model: Annotated[ChatModel, Depends(chat_model)],
    reader: Annotated[BackendReader, Depends(backend_reader)],
    limiter: Annotated[RateLimiter, Depends(rate_limiter)],
) -> ChatOut:
    if len(limiter) > FORGET_IDLE_AFTER:
        limiter.forget_idle()
    if not limiter.allow(request.client.host if request.client else "unknown"):
        raise ApiError(
            429,
            "RATE_LIMITED",
            "Too many questions; try again later.",
            headers={"Retry-After": str(int(RATE_WINDOW_SECONDS))},
        )
    history = [ChatMessage(role=m.role, content=m.content) for m in body.messages]
    try:
        result = await chat(model, reader, history, body.page)
    except AssistantProviderError as error:
        raise ApiError(
            502,
            "ASSISTANT_PROVIDER_ERROR",
            "The assistant's model did not answer.",
            {"reason": error.reason},
        ) from error
    return ChatOut(reply=result.reply, actions=result.actions)
