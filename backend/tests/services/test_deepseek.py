import json
from typing import Any

import httpx
import pytest

from app.services.assistant import AssistantProviderError
from app.services.deepseek import DeepSeekChat

MESSAGES = [{"role": "user", "content": "Привет"}]
TOOLS = [{"type": "function", "function": {"name": "show_on_site"}}]


def deepseek(handler: Any) -> DeepSeekChat:
    return DeepSeekChat(
        "sk-test",
        "https://deepseek.test/",
        "deepseek-chat",
        transport=httpx.MockTransport(handler),
    )


def answer(message: object) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def test_the_models_message_is_returned() -> None:
    sent: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return answer({"role": "assistant", "content": "Здравствуйте"})

    message = await deepseek(handler).complete(MESSAGES, TOOLS)

    assert message == {"role": "assistant", "content": "Здравствуйте"}
    (request,) = sent
    assert str(request.url) == "https://deepseek.test/chat/completions"
    assert request.headers["Authorization"] == "Bearer sk-test"
    payload = json.loads(request.content)
    assert payload["model"] == "deepseek-chat"
    assert payload["messages"] == MESSAGES
    assert payload["tools"] == TOOLS


async def test_without_tools_none_are_sent() -> None:
    payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payloads.append(json.loads(request.content))
        return answer({"role": "assistant", "content": "ok"})

    await deepseek(handler).complete(MESSAGES, None)

    assert "tools" not in payloads[0]


@pytest.mark.parametrize(
    ("status", "reason"),
    [(401, "auth"), (402, "balance"), (429, "busy"), (500, "error"), (503, "error")],
)
async def test_errors_have_a_reason(status: int, reason: str) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "nope"}})

    with pytest.raises(AssistantProviderError) as error:
        await deepseek(handler).complete(MESSAGES, None)

    assert error.value.reason == reason


async def test_no_connection_is_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(AssistantProviderError) as error:
        await deepseek(handler).complete(MESSAGES, None)

    assert error.value.reason == "unreachable"


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"error": "x"}),
        answer("just text"),
    ],
    ids=["not-json", "no-choices", "no-message", "message-not-object"],
)
async def test_a_strange_answer_is_an_error(response: httpx.Response) -> None:
    with pytest.raises(AssistantProviderError) as error:
        await deepseek(lambda request: response).complete(MESSAGES, None)

    assert error.value.reason == "error"
