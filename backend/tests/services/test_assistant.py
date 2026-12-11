import json
from typing import Any

import pytest

from app.domain.billing import Period, Plan
from app.services.assistant import (
    BACKEND_RESULT_LIMIT,
    MAX_HISTORY,
    MAX_TOOL_ROUNDS,
    NO_ANSWER,
    SYSTEM_PROMPT,
    TOOLS,
    BackendAnswer,
    BackendUnavailable,
    ChatMessage,
    PaymentAction,
    ScenarioAction,
    ShowAction,
    backend_get,
    browser_action,
    chat,
)


class FakeReader:
    def __init__(self, answer: BackendAnswer | None = None) -> None:
        self.answer = answer or BackendAnswer(200, '{"status":"ok"}')
        self.calls: list[tuple[str, dict[str, str], bool]] = []
        self.unavailable: str | None = None

    async def get(
        self, path: str, params: dict[str, str], *, login: bool
    ) -> BackendAnswer:
        self.calls.append((path, params, login))
        if self.unavailable is not None:
            raise BackendUnavailable(self.unavailable)
        return self.answer


class FakeModel:
    """Answers from a script; records what it was sent."""

    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = list(replies)
        self.sent: list[tuple[list[dict[str, Any]], bool]] = []

    async def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None
    ) -> dict[str, Any]:
        self.sent.append(([dict(m) for m in messages], tools is not None))
        return self.replies.pop(0)


def text(content: str) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def calls(*tool_calls: tuple[str, object]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": f"call_{n}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
            for n, (name, args) in enumerate(tool_calls)
        ],
    }


QUESTION = [ChatMessage(role="user", content="Где тарифы?")]


# Navigation actions


def test_show_on_site_becomes_a_show_action() -> None:
    action = browser_action("show_on_site", {"target": "plans", "hint": "x" * 100})
    assert action == ShowAction(target="plans", hint="x" * 80)


def test_an_unknown_target_is_refused() -> None:
    assert browser_action("show_on_site", {"target": "admin-panel"}) is None


def test_a_scenario_is_switched() -> None:
    assert browser_action("set_demo_scenario", {"scenario": "fire"}) == (
        ScenarioAction(scenario="fire")
    )
    assert browser_action("set_demo_scenario", {"scenario": "flood"}) is None


def test_payment_steps_fill_defaults_for_bad_values() -> None:
    action = browser_action(
        "show_payment_steps",
        {"plan": "campus", "period": "week", "cameras": True, "email": None},
    )
    assert action == PaymentAction(
        plan=Plan.CAMPUS,
        period=Period.MONTH,
        cameras=1,
        organization="",
        email="",
    )


def test_payment_steps_keep_what_the_person_gave() -> None:
    action = browser_action(
        "show_payment_steps",
        {
            "plan": "start",
            "period": "year",
            "cameras": 3,
            "organization": "KBTU",
            "email": "a@kbtu.kz",
        },
    )
    assert action == PaymentAction(
        plan=Plan.START,
        period=Period.YEAR,
        cameras=3,
        organization="KBTU",
        email="a@kbtu.kz",
    )


def test_payment_steps_need_a_known_plan() -> None:
    assert browser_action("show_payment_steps", {"plan": "gold"}) is None


# backend_get


async def test_a_public_endpoint_is_read_without_login() -> None:
    reader = FakeReader()
    result = await backend_get(reader, {"endpoint": "health_ready"})
    assert result == {"http_status": 200, "body": '{"status":"ok"}'}
    assert reader.calls == [("/api/v1/health/ready", {}, False)]


async def test_an_id_is_put_into_the_path_and_login_is_used() -> None:
    reader = FakeReader()
    await backend_get(reader, {"endpoint": "incident", "id": "abc-123"})
    assert reader.calls == [("/api/v1/incidents/abc-123", {}, True)]


@pytest.mark.parametrize(
    "item_id", ["", "../auth/me", "a/b", "x" * 65, "id?status=NEW"]
)
async def test_an_unsafe_id_is_refused(item_id: str) -> None:
    reader = FakeReader()
    result = await backend_get(reader, {"endpoint": "incident", "id": item_id})
    assert "error" in result
    assert reader.calls == []


async def test_an_endpoint_outside_the_list_is_refused() -> None:
    reader = FakeReader()
    for endpoint in ["audit", "auth_me", None, "archive_clips"]:
        result = await backend_get(reader, {"endpoint": endpoint})
        assert "error" in result
    assert reader.calls == []


async def test_query_keys_are_filtered_and_values_cut() -> None:
    reader = FakeReader()
    query = {"status": "NEW", "bad key": "x", "long": "v" * 200}
    query |= {f"k{n}": "1" for n in range(20)}
    await backend_get(reader, {"endpoint": "incidents", "query": query})
    ((_, params, _),) = reader.calls
    assert params["status"] == "NEW"
    assert "bad key" not in params
    assert params["long"] == "v" * 100
    assert len(params) <= 10


async def test_a_long_answer_is_cut() -> None:
    reader = FakeReader(BackendAnswer(200, "x" * (BACKEND_RESULT_LIMIT + 50)))
    result = await backend_get(reader, {"endpoint": "cameras"})
    assert result["body"].startswith("x" * BACKEND_RESULT_LIMIT)
    assert result["body"].endswith("(ответ обрезан)")


async def test_an_unavailable_backend_is_reported_to_the_model() -> None:
    reader = FakeReader()
    reader.unavailable = "Помощник не смог войти в систему."
    result = await backend_get(reader, {"endpoint": "cameras"})
    assert result == {"error": "Помощник не смог войти в систему."}


# The chat loop


async def test_a_plain_answer_is_returned() -> None:
    model = FakeModel(text("  Тарифы на странице pricing.html.  "))

    result = await chat(model, FakeReader(), QUESTION, "pricing.html")

    assert result.reply == "Тарифы на странице pricing.html."
    assert result.actions == []
    ((messages, offered_tools),) = model.sent
    assert offered_tools
    assert messages[0]["role"] == "system"
    assert "pricing.html (Тарифы и оплата)" in messages[0]["content"]
    assert messages[1:] == [{"role": "user", "content": "Где тарифы?"}]


async def test_only_the_last_messages_are_sent() -> None:
    history = [ChatMessage(role="user", content=f"q{n}") for n in range(30)]
    model = FakeModel(text("ok"))

    await chat(model, FakeReader(), history, "index.html")

    sent = model.sent[0][0][1:]
    assert len(sent) == MAX_HISTORY
    assert sent[-1]["content"] == "q29"


async def test_tool_results_go_back_to_the_model() -> None:
    reader = FakeReader(BackendAnswer(200, "[]"))
    model = FakeModel(
        calls(
            ("show_on_site", {"target": "plans"}),
            ("backend_get", {"endpoint": "cameras"}),
        ),
        text("Показал тарифы, камер пока нет."),
    )

    result = await chat(model, reader, QUESTION, "index.html")

    assert result.reply == "Показал тарифы, камер пока нет."
    assert result.actions == [ShowAction(target="plans", hint="")]
    second = model.sent[1][0]
    assert second[-3]["tool_calls"][0]["function"]["name"] == "show_on_site"
    assert second[-2] == {
        "role": "tool",
        "tool_call_id": "call_0",
        "content": json.dumps(
            {"status": "будет показано в браузере после ответа"}, ensure_ascii=False
        ),
    }
    assert json.loads(second[-1]["content"]) == {"http_status": 200, "body": "[]"}


async def test_bad_tool_calls_are_answered_with_errors() -> None:
    model = FakeModel(
        calls(
            ("show_on_site", "{not json"),
            ("rm_rf", {}),
            ("show_on_site", '"a string"'),
        ),
        text("Не вышло."),
    )

    result = await chat(model, FakeReader(), QUESTION, "index.html")

    results = [json.loads(m["content"]) for m in model.sent[1][0][-3:]]
    assert results == [
        {"error": "неверные параметры"},
        {"error": "неизвестный инструмент"},
        {"error": "неверные параметры"},
    ]
    assert result.actions == []


async def test_the_last_round_offers_no_tools() -> None:
    model = FakeModel(
        *[calls(("set_demo_scenario", {"scenario": "fire"}))] * MAX_TOOL_ROUNDS,
        text("Готово, сценарий Пожар."),
    )

    result = await chat(model, FakeReader(), QUESTION, "index.html")

    assert [offered for _, offered in model.sent] == [True] * MAX_TOOL_ROUNDS + [False]
    assert result.reply == "Готово, сценарий Пожар."


async def test_tool_calls_without_tools_are_not_run() -> None:
    reader = FakeReader()
    model = FakeModel(
        *[calls(("show_on_site", {"target": "plans"}))] * MAX_TOOL_ROUNDS,
        calls(("backend_get", {"endpoint": "cameras"})),
    )

    result = await chat(model, reader, QUESTION, "index.html")

    assert result.reply == NO_ANSWER
    assert reader.calls == []


async def test_at_most_five_actions_are_returned() -> None:
    six = [("show_on_site", {"target": "plans"})] * 6
    model = FakeModel(calls(*six), text("ok"))

    result = await chat(model, FakeReader(), QUESTION, "index.html")

    assert len(result.actions) == 5


async def test_an_empty_answer_says_done() -> None:
    model = FakeModel({"role": "assistant", "content": None})

    result = await chat(model, FakeReader(), QUESTION, "index.html")

    assert result.reply == "Готово."


# The prompt and tools


def test_the_prompt_quotes_the_prices_the_checkout_charges() -> None:
    for line in (
        "Start: до 4 камер",
        "29 900 ₸ в месяц или 304 980 ₸ за год",
        "99 900 ₸ в месяц или 1 018 980 ₸ за год",
        "249 900 ₸ в месяц или 2 548 980 ₸ за год",
    ):
        assert line in SYSTEM_PROMPT


def test_the_model_is_offered_only_read_endpoints() -> None:
    (backend,) = [t for t in TOOLS if t["function"]["name"] == "backend_get"]
    endpoints = backend["function"]["parameters"]["properties"]["endpoint"]["enum"]
    assert set(endpoints) == {
        "health_live",
        "health_ready",
        "cameras",
        "camera_status",
        "camera_zones",
        "incidents",
        "incident",
        "incident_history",
    }
