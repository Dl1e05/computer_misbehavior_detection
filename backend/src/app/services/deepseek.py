"""DeepSeek as the assistant's ChatModel (OpenAI-compatible chat API)."""

import logging
from typing import Any

import httpx

from app.services.assistant import AssistantProviderError

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 60.0
TEMPERATURE = 0.3
MAX_TOKENS = 600

# DeepSeek's answer -> the reason the API reports.
_REASONS = {401: "auth", 402: "balance", 429: "busy"}


class DeepSeekChat:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        transport: httpx.AsyncBaseTransport | None = None,  # tests only
    ) -> None:
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._transport = transport

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": TEMPERATURE,
            "max_tokens": MAX_TOKENS,
        }
        if tools is not None:
            payload["tools"] = tools
        try:
            async with httpx.AsyncClient(
                transport=self._transport, timeout=TIMEOUT_SECONDS
            ) as http:
                response = await http.post(
                    self._url,
                    json=payload,
                    headers={"Authorization": f"Bearer {self._api_key}"},
                )
        except httpx.HTTPError as error:
            logger.warning("DeepSeek request failed: %s", type(error).__name__)
            raise AssistantProviderError("unreachable") from error
        if response.status_code != 200:
            # The body is DeepSeek's error text; the key is never in it.
            logger.warning(
                "DeepSeek error %s: %s", response.status_code, response.text[:300]
            )
            raise AssistantProviderError(_REASONS.get(response.status_code, "error"))
        try:
            message = response.json()["choices"][0]["message"]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            logger.warning("DeepSeek answer has no message")
            raise AssistantProviderError("error") from error
        if not isinstance(message, dict):
            raise AssistantProviderError("error")
        return message
