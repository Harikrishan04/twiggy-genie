"""Tests for Genie tool loop, consent gates, SSE chat, and static UI using a fake LLM."""

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
import httpx2
import openai
import psycopg
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth

from app import genie
from test_auth import auth_database  # noqa: F401
from test_mcp import _issue_eval_token, mcp_catalog, server_url  # noqa: F401


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction


@dataclass
class FakeMessage:
    content: str | None = None
    tool_calls: list[FakeToolCall] | None = None


@dataclass
class FakeChoice:
    message: FakeMessage


@dataclass
class FakeCompletion:
    choices: list[FakeChoice]


def _text_reply(text: str) -> FakeCompletion:
    return FakeCompletion(choices=[FakeChoice(message=FakeMessage(content=text))])


def _tool_reply(*calls: tuple[str, str, dict[str, Any]], content: str | None = None) -> FakeCompletion:
    return FakeCompletion(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    content=content,
                    tool_calls=[
                        FakeToolCall(
                            id=call_id,
                            function=FakeFunction(name=name, arguments=json.dumps(args)),
                        )
                        for call_id, name, args in calls
                    ],
                )
            )
        ]
    )


def _rate_limit_error(retry_after: str | None = None) -> openai.RateLimitError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    request = httpx2.Request("POST", "https://llm.example/v1/chat/completions")
    response = httpx2.Response(429, headers=headers, request=request)
    return openai.RateLimitError("rate limited", response=response, body={"error": "rate_limit"})


class FakeCompletions:
    def __init__(self, script: list[Any]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(
            {
                "model": kwargs.get("model"),
                "messages": json.loads(json.dumps(kwargs.get("messages", []))),
                "tools": json.loads(json.dumps(kwargs.get("tools", []))),
            }
        )
        if not self._script:
            raise AssertionError("Fake LLM ran out of scripted responses")
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeLLMClient:
    def __init__(self, script: list[Any]) -> None:
        self.chat = type("Chat", (), {"completions": FakeCompletions(script)})()

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.chat.completions.calls

    async def close(self) -> None:
        return None


def _parse_sse(body: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for frame in body.split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _order_count(db_url: str) -> int:
    with psycopg.connect(db_url) as conn:
        return int(conn.execute("SELECT count(*) FROM orders").fetchone()[0])


def _install_fake_llm(monkeypatch: pytest.MonkeyPatch, fake: FakeLLMClient) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://fake.llm/v1")
    monkeypatch.setenv("LLM_API_KEY", "fake-key")
    monkeypatch.setenv("LLM_MODEL", "fake-model")
    monkeypatch.setattr(genie, "create_llm_client", lambda config: fake)


def test_static_page_contains_required_controls(server_url: str) -> None:
    response = httpx.get(f"{server_url}/", timeout=10)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert "<h1>Twiggy Genie</h1>" in html
    assert 'id="login-form"' in html
    assert 'id="signup-form"' in html
    assert 'id="chat-form"' in html
    assert 'id="cart-body"' in html
    assert "/api/chat" in html
    assert "/api/chat/preview" in html
    assert "/api/chat/confirm" in html
    assert "Acknowledge over budget" in html
    assert "Acknowledge high value" in html
    assert "Confirm order" in html


def test_chat_endpoints_require_bearer_auth(server_url: str, mcp_catalog: None) -> None:
    assert httpx.post(
        f"{server_url}/api/chat",
        json={"messages": [{"role": "user", "content": "hi"}]},
        timeout=10,
    ).status_code == 401
    assert httpx.post(
        f"{server_url}/api/chat/preview",
        json={},
        timeout=10,
    ).status_code == 401
    assert httpx.post(
        f"{server_url}/api/chat/confirm",
        json={"confirmation_id": "00000000-0000-0000-0000-000000000000"},
        timeout=10,
    ).status_code == 401


def test_missing_llm_config_streams_clean_error(
    server_url: str, mcp_catalog: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    token = _issue_eval_token(server_url)
    response = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg food"}]},
        timeout=10,
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert "LLM" in events[0]["detail"]


def test_happy_path_chat_never_exposes_place_order_and_waits_for_confirm(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=["dairy"], budget=500)
    fake = FakeLLMClient(
        [
            _tool_reply(("c1", "search_restaurants", {"cuisine": "Indian"})),
            _tool_reply(("c2", "add_to_cart", {"dish_id": "r1-veg", "quantity": 2})),
            _tool_reply(("c3", "preview_order", {})),
            _text_reply("Your preview is ready. Please click Confirm order to place it."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    response = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Order 2 veg dishes from Indian spot"}]},
        timeout=20,
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)

    # Verify tool list sent to LLM excludes place_order and preview ack flags.
    tool_names = {tool["function"]["name"] for tool in fake.calls[0]["tools"]}
    assert "place_order" not in tool_names
    assert tool_names == {
        "search_restaurants",
        "get_menu",
        "add_to_cart",
        "view_cart",
        "preview_order",
        "track_order",
        "cancel_order",
    }
    preview_tool = next(t for t in fake.calls[0]["tools"] if t["function"]["name"] == "preview_order")
    preview_props = preview_tool["function"]["parameters"].get("properties", {})
    assert "acknowledge_high_value" not in preview_props
    assert "acknowledge_over_budget" not in preview_props

    # Verify streamed events show tool calls, live cart, preview, assistant text, and done.
    event_types = [e["type"] for e in events]
    assert "tool_call" in event_types
    assert "tool_result" in event_types
    assert "cart" in event_types
    assert "preview" in event_types
    assert event_types[-1] == "done"

    cart_event = next(e for e in events if e["type"] == "cart")
    assert cart_event["cart"]["total"] == 300

    preview_event = next(e for e in events if e["type"] == "preview")
    confirmation_id = preview_event["preview"]["confirmation_id"]
    assert confirmation_id is not None

    # Confirmation id must be redacted from the tool_result returned to the LLM.
    preview_tool_result = next(
        e for e in events if e["type"] == "tool_result" and e["name"] == "preview_order"
    )
    assert preview_tool_result["result"]["confirmation_id"] is None
    assert preview_tool_result["result"]["ready_to_confirm"] is True
    last_llm_messages = fake.calls[-1]["messages"]
    preview_msg = next(m for m in last_llm_messages if m.get("role") == "tool" and m.get("tool_call_id") == "c3")
    assert confirmation_id not in preview_msg["content"]

    # No order exists before the user clicks Confirm.
    assert _order_count(auth_database) == 0

    # Confirming places the order via /mcp and empties the cart.
    confirmed = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(token),
        json={"confirmation_id": confirmation_id},
        timeout=10,
    )
    assert confirmed.status_code == 201
    order = confirmed.json()
    assert order["status"] == "PLACED"
    assert order["total"] == 300
    assert _order_count(auth_database) == 1

    # Reusing the same confirmation id fails with 409.
    reused = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(token),
        json={"confirmation_id": confirmation_id},
        timeout=10,
    )
    assert reused.status_code == 409

    # Cart is empty after placing order.
    cart = httpx.get(f"{server_url}/api/cart", headers=_auth_headers(token), timeout=10).json()
    assert cart["items"] == []


def test_llm_cannot_call_place_order_or_set_ack_flags(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=500)
    fake = FakeLLMClient(
        [
            _tool_reply(("c1", "add_to_cart", {"dish_id": "r1-big", "quantity": 2})),
            _tool_reply(
                (
                    "c2",
                    "preview_order",
                    {"acknowledge_high_value": True, "acknowledge_over_budget": True},
                )
            ),
            _tool_reply(
                ("c3", "place_order", {"confirmation_id": "00000000-0000-0000-0000-000000000000"})
            ),
            _text_reply("Please click the acknowledgement buttons in the UI."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    response = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Buy 2 feast platters now"}]},
        timeout=20,
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)

    # Preview call arguments were forced to false.
    preview_call = next(e for e in events if e["type"] == "tool_call" and e["name"] == "preview_order")
    assert preview_call["arguments"]["acknowledge_high_value"] is False
    assert preview_call["arguments"]["acknowledge_over_budget"] is False

    preview_event = next(e for e in events if e["type"] == "preview")
    assert preview_event["preview"]["over_budget"] is True
    assert preview_event["preview"]["requires_reconfirm"] is True
    assert preview_event["preview"]["confirmation_id"] is None

    # Direct place_order attempt from LLM was blocked.
    place_result = next(e for e in events if e["type"] == "tool_result" and e["name"] == "place_order")
    assert place_result["is_error"] is True
    assert "confirm" in place_result["result"]["error"].lower()
    assert _order_count(auth_database) == 0

    # User clicking only over-budget ack still does not mint confirmation_id.
    partial_ack = httpx.post(
        f"{server_url}/api/chat/preview",
        headers=_auth_headers(token),
        json={"acknowledge_over_budget": True, "acknowledge_high_value": False},
        timeout=10,
    )
    assert partial_ack.status_code == 200
    assert partial_ack.json()["confirmation_id"] is None

    # User clicking both acks mints confirmation_id, then Confirm places the order.
    full_ack = httpx.post(
        f"{server_url}/api/chat/preview",
        headers=_auth_headers(token),
        json={"acknowledge_over_budget": True, "acknowledge_high_value": True},
        timeout=10,
    )
    assert full_ack.status_code == 200
    confirmation_id = full_ack.json()["confirmation_id"]
    assert confirmation_id is not None

    placed = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(token),
        json={"confirmation_id": confirmation_id},
        timeout=10,
    )
    assert placed.status_code == 201
    assert placed.json()["total"] == 2400
    assert _order_count(auth_database) == 1


def test_vague_request_asks_single_clarifying_question(
    server_url: str, mcp_catalog: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    fake = FakeLLMClient([_text_reply("What cuisine or dish are you in the mood for today?")])
    _install_fake_llm(monkeypatch, fake)

    response = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "I'm hungry"}]},
        timeout=10,
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [e["type"] for e in events] == ["assistant", "done"]
    assert events[0]["text"].endswith("?")
    assert events[1]["steps"] == 1
    assert "ONE short clarifying question" in fake.calls[0]["messages"][0]["content"]


def test_tool_loop_caps_at_max_8_steps(
    server_url: str, mcp_catalog: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    fake = FakeLLMClient([_tool_reply((f"c{i}", "view_cart", {})) for i in range(12)])
    _install_fake_llm(monkeypatch, fake)

    response = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "loop forever"}]},
        timeout=20,
    )
    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert len(fake.calls) == 8
    done = events[-1]
    assert done["type"] == "done"
    assert done["steps"] == 8
    assert done["limit_reached"] is True


def test_rate_limit_retries_are_bounded() -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    async def run() -> None:
        recovering = FakeLLMClient(
            [
                _rate_limit_error(retry_after="0.25"),
                _rate_limit_error(),
                _text_reply("ok"),
            ]
        )
        result = await genie.call_llm_with_retry(
            recovering,
            model="fake",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
            max_retries=3,
            base_delay=0.5,
            sleep_fn=fake_sleep,
        )
        assert result.choices[0].message.content == "ok"
        assert len(recovering.calls) == 3
        assert sleeps == [0.25, 1.0]

        sleeps.clear()
        always_limited = FakeLLMClient([_rate_limit_error() for _ in range(5)])
        with pytest.raises(Exception) as exc_info:
            await genie.call_llm_with_retry(
                always_limited,
                model="fake",
                messages=[{"role": "user", "content": "hi"}],
                tools=[],
                max_retries=2,
                base_delay=0.5,
                sleep_fn=fake_sleep,
            )
        assert getattr(exc_info.value, "status_code", None) == 429
        assert len(always_limited.calls) == 3
        assert sleeps == [0.5, 1.0]

    asyncio.run(run())


def test_diet_allergen_closed_and_other_user_guardrails(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jain_token = _issue_eval_token(server_url, diet="jain", allergens=["dairy"], budget=500)
    egg_token = _issue_eval_token(server_url, diet="eggetarian", allergens=[], budget=500)

    fake = FakeLLMClient(
        [
            _tool_reply(("c1", "add_to_cart", {"dish_id": "r1-veg", "quantity": 1})),
            _tool_reply(("c2", "add_to_cart", {"dish_id": "r1-dairy", "quantity": 1})),
            _tool_reply(("c3", "add_to_cart", {"dish_id": "r1-jain", "quantity": 1})),
            _tool_reply(("c4", "preview_order", {})),
            _text_reply("Preview ready for your Jain order."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(jain_token),
        json={"messages": [{"role": "user", "content": "Add jain meal"}]},
        timeout=20,
    )
    events = _parse_sse(resp.text)
    results = {e["id"]: e for e in events if e["type"] == "tool_result"}
    assert results["c1"]["is_error"] is True
    assert "diet" in results["c1"]["result"]["error"].lower()
    assert results["c2"]["is_error"] is True
    assert "allergen" in results["c2"]["result"]["error"].lower()
    assert results["c3"]["is_error"] is False
    confirmation_id = UUID(next(e for e in events if e["type"] == "preview")["preview"]["confirmation_id"])

    # Another user cannot confirm Jain user's confirmation_id.
    other_confirm = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(egg_token),
        json={"confirmation_id": str(confirmation_id)},
        timeout=10,
    )
    assert other_confirm.status_code == 409

    # Eggetarian diet rejects nonveg dish via MCP tool loop.
    async def check_egg() -> None:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(egg_token)) as client:
            rejected = await client.call_tool("add_to_cart", {"dish_id": "r1-meat", "quantity": 1})
            assert rejected.is_error is True

    asyncio.run(check_egg())

    # Restaurant closing after add blocks /api/chat/preview with 409.
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")
    closed_preview = httpx.post(
        f"{server_url}/api/chat/preview",
        headers=_auth_headers(jain_token),
        json={},
        timeout=10,
    )
    assert closed_preview.status_code == 409
