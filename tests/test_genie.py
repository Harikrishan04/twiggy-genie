"""Tests for Genie tool loop, consent gates, SSE chat, and static UI using a fake LLM."""

import asyncio
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
import httpx2
import openai
import psycopg
import pytest
from mcp import Client
from mcp.client.oauth import BearerAuth

from app import genie, main
from test_auth import auth_database  # noqa: F401
from test_mcp import _issue_eval_token, mcp_catalog, run_server  # noqa: F401


@pytest.fixture
def server_url(auth_database: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    with run_server() as url:
        monkeypatch.setenv("MCP_URL", f"{url}/mcp")
        yield url


@dataclass
class FakeFunction:
    name: str
    arguments: str


@dataclass
class FakeToolCall:
    id: str
    function: FakeFunction
    extra_content: Any = None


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


def _bad_request_error(code: str = "tool_use_failed", message: str = "Tool call validation failed") -> openai.BadRequestError:
    request = httpx2.Request("POST", "https://llm.example/v1/chat/completions")
    response = httpx2.Response(400, request=request)
    return openai.BadRequestError(
        message,
        response=response,
        body={"error": {"code": code, "message": message}},
    )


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
                "max_completion_tokens": kwargs.get("max_completion_tokens"),
                "reasoning_effort": kwargs.get("reasoning_effort"),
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
    assert "conversation_id" in html
    assert "randomUUID" in html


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

    # Confirmation id must be omitted from SSE tool_result and redacted from the LLM message.
    preview_tool_result = next(
        e for e in events if e["type"] == "tool_result" and e["name"] == "preview_order"
    )
    assert "confirmation_id" not in preview_tool_result["result"]
    assert confirmation_id not in json.dumps(preview_tool_result["result"])
    last_llm_messages = fake.calls[-1]["messages"]
    preview_msg = next(m for m in last_llm_messages if m.get("role") == "tool" and m.get("tool_call_id") == "c3")
    preview_msg_payload = json.loads(preview_msg["content"])
    assert preview_msg_payload["confirmation_id"] is None
    assert preview_msg_payload["ready_to_confirm"] is True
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


def test_ui_safe_tool_payload_strips_confirmation_id_and_tokens() -> None:
    payload = {
        "restaurant_id": "r1",
        "confirmation_id": "11111111-1111-1111-1111-111111111111",
        "token": "secret-token",
        "access_token": "secret-access",
        "items": [
            {
                "dish_id": "r1-veg",
                "name": "veg dish",
                "unit_price": 150,
                "quantity": 2,
                "line_total": 300,
                "confirmation_id": "nested-secret",
            }
        ],
        "meta": {"refresh_token": "nested-token", "eta_minutes": 25},
        "total": 300,
    }
    safe = genie._ui_safe_tool_payload(payload)
    serialized = json.dumps(safe)
    assert "confirmation_id" not in serialized
    assert "secret-token" not in serialized
    assert "secret-access" not in serialized
    assert "nested-secret" not in serialized
    assert "nested-token" not in serialized
    assert safe["restaurant_id"] == "r1"
    assert safe["total"] == 300
    assert safe["items"][0]["name"] == "veg dish"
    assert safe["meta"]["eta_minutes"] == 25


def test_sse_tool_result_carries_full_result_without_confirmation_id(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=500)
    fake = FakeLLMClient(
        [
            _tool_reply(("c1", "search_restaurants", {"cuisine": "Indian"})),
            _tool_reply(("c2", "get_menu", {"restaurant_id": "r1"})),
            _tool_reply(("c3", "add_to_cart", {"dish_id": "r1-veg", "quantity": 2})),
            _tool_reply(("c4", "preview_order", {})),
            _text_reply("Ready to confirm."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Show menu and preview 2 veg dishes"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    by_name = {e["name"]: e for e in events if e["type"] == "tool_result"}

    search_res = by_name["search_restaurants"]["result"]
    assert search_res["restaurants"]
    first_rest = search_res["restaurants"][0]
    for field in ("name", "cuisine", "rating", "eta_minutes", "dishes"):
        assert field in first_rest

    menu_res = by_name["get_menu"]["result"]
    assert menu_res["dishes"]
    first_dish = menu_res["dishes"][0]
    for field in ("name", "price", "veg_type", "spice_level"):
        assert field in first_dish

    cart_res = by_name["add_to_cart"]["result"]
    assert cart_res["total"] == 300
    assert cart_res["items"][0]["quantity"] == 2
    assert cart_res["items"][0]["unit_price"] == 150
    assert cart_res["items"][0]["line_total"] == 300

    preview_event = next(e for e in events if e["type"] == "preview")
    confirmation_id = preview_event["preview"]["confirmation_id"]
    assert confirmation_id is not None

    preview_res = by_name["preview_order"]["result"]
    assert preview_res["restaurant_id"] == "r1"
    assert preview_res["total"] == 300
    assert preview_res["items"][0]["quantity"] == 2
    assert preview_res["eta_minutes"] > 0
    assert "over_budget" in preview_res
    assert "requires_reconfirm" in preview_res
    assert "expires_at" in preview_res
    assert "confirmation_id" not in preview_res
    assert "ready_to_confirm" not in preview_res
    assert confirmation_id not in json.dumps(preview_res)

    confirmed = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(token),
        json={"confirmation_id": confirmation_id},
        timeout=10,
    )
    assert confirmed.status_code == 201
    order_id = confirmed.json()["id"]

    track_fake = FakeLLMClient(
        [
            _tool_reply(("t1", "track_order", {"order_id": order_id})),
            _text_reply("Your order is placed."),
        ]
    )
    _install_fake_llm(monkeypatch, track_fake)

    track_resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Track my order"}]},
        timeout=20,
    )
    assert track_resp.status_code == 200
    track_events = _parse_sse(track_resp.text)
    track_result = next(e for e in track_events if e["type"] == "tool_result" and e["name"] == "track_order")
    order_res = track_result["result"]
    assert order_res["id"] == order_id
    assert order_res["total"] == 300
    assert order_res["items"][0]["quantity"] == 2
    assert order_res["status"] == "PLACED"
    assert order_res["events"]
    assert "confirmation_id" not in order_res
    assert confirmation_id not in json.dumps(order_res)
    assert confirmation_id not in track_fake.calls[-1]["messages"][-1]["content"]


def test_prompt_forbids_adding_unchosen_dishes(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = genie.SYSTEM_PROMPT.lower()
    assert "3 options" in prompt
    assert "add_to_cart" in prompt
    assert "ask which" in prompt

    token = _issue_eval_token(server_url)
    fake = FakeLLMClient([_text_reply("Here are 3 options: which one would you like?")])
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "something spicy under 500"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    system_message = fake.calls[0]["messages"][0]["content"]
    assert system_message.startswith(genie.SYSTEM_PROMPT)


def test_double_confirm_places_single_order(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    added = httpx.post(
        f"{server_url}/api/cart/items",
        headers=_auth_headers(token),
        json={"dish_id": "r1-veg", "quantity": 1},
        timeout=10,
    )
    assert added.status_code == 200

    preview = httpx.post(
        f"{server_url}/api/chat/preview",
        headers=_auth_headers(token),
        json={},
        timeout=10,
    )
    assert preview.status_code == 200
    confirmation_id = preview.json()["confirmation_id"]
    assert confirmation_id is not None

    def confirm_once() -> httpx.Response:
        return httpx.post(
            f"{server_url}/api/chat/confirm",
            headers=_auth_headers(token),
            json={"confirmation_id": confirmation_id},
            timeout=10,
        )

    async def run_both() -> list[httpx.Response]:
        return await asyncio.gather(
            asyncio.to_thread(confirm_once),
            asyncio.to_thread(confirm_once),
        )

    responses = asyncio.run(run_both())
    statuses = sorted(r.status_code for r in responses)
    assert statuses == [201, 409]
    failed = next(r for r in responses if r.status_code == 409)
    assert "confirmation" in failed.json()["detail"].lower()
    assert _order_count(auth_database) == 1


def test_sse_error_event_streams_readable_reason(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    request = httpx2.Request("POST", "https://llm.example/v1/chat/completions")
    response = httpx2.Response(500, request=request)
    fake = FakeLLMClient([openai.InternalServerError("boom", response=response, body={})])
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg food"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert "500" in events[0]["detail"]
    assert "Traceback" not in events[0]["detail"]


def test_prompt_explains_profile_filtering_without_guessing() -> None:
    prompt = genie.SYSTEM_PROMPT.lower()
    assert "diet" in prompt
    assert "allergens" in prompt
    assert "isn't available for their profile" in prompt
    assert "don't guess why" in prompt


def test_price_and_spice_limits_remembered_and_enforced(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET spice_level = 4 WHERE id = 'r1-veg'")
        conn.execute("UPDATE dishes SET spice_level = 1 WHERE id = 'r1-jain'")
        conn.execute("UPDATE dishes SET spice_level = 4, price = 450 WHERE id = 'r1-egg'")

    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=600)
    fake = FakeLLMClient(
        [
            _tool_reply(("c1", "search_restaurants", {"cuisine": "Indian", "max_price": 300, "min_spice": 3})),
            _tool_reply(("c2", "get_menu", {"restaurant_id": "r1"})),
            _tool_reply(("c3", "get_menu", {"restaurant_id": "r1", "max_price": 500})),
            _tool_reply(("c4", "get_menu", {"restaurant_id": "r1"})),
            _text_reply("Filtered menus checked."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Show spicy Indian under 300"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    calls = {e["id"]: e for e in events if e["type"] == "tool_call"}
    results = {e["id"]: e for e in events if e["type"] == "tool_result"}

    # Step 2 omitted both limits -> genie enforced max_price=300 and min_spice=3.
    assert calls["c2"]["arguments"]["max_price"] == 300
    assert calls["c2"]["arguments"]["min_spice"] == 3
    assert [d["id"] for d in results["c2"]["result"]["dishes"]] == ["r1-veg"]

    # Step 3 provided a newer max_price=500 -> replaces 300 while keeping min_spice=3.
    assert calls["c3"]["arguments"]["max_price"] == 500
    assert calls["c3"]["arguments"]["min_spice"] == 3
    assert {d["id"] for d in results["c3"]["result"]["dishes"]} == {"r1-veg", "r1-egg"}

    # Step 4 omitted both -> enforces the user's max_price=300 and min_spice=3, not the model's 500.
    assert calls["c4"]["arguments"]["max_price"] == 300
    assert calls["c4"]["arguments"]["min_spice"] == 3

    # User message extraction: newer user limit replaces older one.
    extracted = genie.extract_user_limits(
        [
            genie.ChatMessage(role="user", content="Something extra spicy under 500"),
            genie.ChatMessage(role="assistant", content="What cuisine?"),
            genie.ChatMessage(role="user", content="Actually under 250, mild, ETA under 30 min"),
        ]
    )
    assert extracted == {"max_price": 250, "min_spice": 0}


def test_request_size_stays_under_3000_tokens_and_compacts_payloads(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with psycopg.connect(auth_database) as conn:
        for r_idx in range(1, 6):
            rid = f"bulk-r{r_idx}"
            conn.execute(
                "INSERT INTO restaurants VALUES (%s,%s,'Mumbai','Thai',%s,19.076,72.8777,4.6,'all day',true,2)",
                (rid, f"Bulk Restaurant {r_idx}", "INJECTED"),
            )
            for d_idx in range(1, 13):
                conn.execute(
                    "INSERT INTO dishes VALUES (%s,%s,%s,'veg',true,2,'{}',%s,15,4.4)",
                    (f"{rid}-d{d_idx}", rid, f"Thai Dish {r_idx}-{d_idx}", 100 + d_idx * 10),
                )

    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    history = [
        {"role": "user", "content": f"Turn {i}: I want Thai food"}
        if i % 2 == 0
        else {"role": "assistant", "content": f"Reply {i}: sure, checking options."}
        for i in range(10)
    ]
    history.append({"role": "user", "content": "Show Thai options"})
    fake = FakeLLMClient(
        [
            _tool_reply(("s1", "search_restaurants", {"cuisine": "Thai", "limit": 20})),
            _tool_reply(("m1", "get_menu", {"restaurant_id": "bulk-r1"})),
            _text_reply("Here are 3 Thai options."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": history},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    # SSE tool_result still carries the full result.
    search_sse = next(e for e in events if e["type"] == "tool_result" and e["name"] == "search_restaurants")
    assert len(search_sse["result"]["restaurants"]) == 5
    menu_sse = next(e for e in events if e["type"] == "tool_result" and e["name"] == "get_menu")
    assert len(menu_sse["result"]["dishes"]) == 12

    for call in fake.calls:
        assert call["max_completion_tokens"] == 600
        assert call["reasoning_effort"] == "low"
        serialized_tools = json.dumps(call["tools"])
        assert '"title"' not in serialized_tools
        assert "outputSchema" not in serialized_tools
        user_msgs = [m for m in call["messages"] if m.get("role") == "user"]
        assert len(user_msgs) <= 3
        sizes = genie.estimate_request_sizes(call["messages"], call["tools"])
        assert sizes["total"] < 3000, f"Request exceeded budget: {sizes}"

    # Compact search_restaurants sent to LLM has <= 3 restaurants and <= 8 dishes total.
    step2_tool_msgs = [m for m in fake.calls[1]["messages"] if m.get("role") == "tool"]
    compact_search = json.loads(step2_tool_msgs[0]["content"])
    assert len(compact_search["restaurants"]) <= 3
    assert sum(len(r["dishes"]) for r in compact_search["restaurants"]) <= 8

    # Step 3 replaces older search tool result with a short note; latest menu has <= 8 dishes.
    step3_tool_msgs = {m["tool_call_id"]: m["content"] for m in fake.calls[2]["messages"] if m.get("role") == "tool"}
    assert "omitted" in step3_tool_msgs["s1"].lower()
    compact_menu = json.loads(step3_tool_msgs["m1"])
    assert len(compact_menu["dishes"]) <= 8


def test_rate_limit_waits_retry_after_up_to_60s_and_streams_status(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    token = _issue_eval_token(server_url)
    fake = FakeLLMClient([_rate_limit_error(retry_after="90"), _text_reply("Recovered!")])
    _install_fake_llm(monkeypatch, fake)

    async def run() -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        async for event in genie.run_genie_turn(
            mcp_url=f"{server_url}/mcp",
            user_token=token,
            messages=[genie.ChatMessage(role="user", content="veg food")],
            llm_client=fake,
            model="fake-model",
            sleep_fn=fake_sleep,
        ):
            out.append(event)
        return out

    events = asyncio.run(run())
    assert sleeps == [60.0]
    status_events = [e for e in events if e["type"] == "status"]
    assert status_events
    assert "waiting for the model" in status_events[0]["text"].lower()
    assert any(e["type"] == "assistant" and e["text"] == "Recovered!" for e in events)


def test_optional_tool_params_allow_null_and_null_args_are_dropped(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    fake = FakeLLMClient(
        [
            _tool_reply(
                (
                    "s1",
                    "search_restaurants",
                    {"cuisine": None, "veg": True, "max_price": None, "min_spice": None, "limit": None},
                )
            ),
            _text_reply("Here are open veg restaurants."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg restaurants"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    tools_by_name = {t["function"]["name"]: t["function"]["parameters"] for t in fake.calls[0]["tools"]}
    assert "place_order" not in tools_by_name
    assert "acknowledge_high_value" not in tools_by_name["preview_order"].get("properties", {})
    assert "acknowledge_over_budget" not in tools_by_name["preview_order"].get("properties", {})

    search_props = tools_by_name["search_restaurants"]["properties"]
    for opt_name in ("cuisine", "veg", "max_price", "min_spice", "min_rating", "max_eta", "limit"):
        param_type = search_props[opt_name]["type"]
        assert isinstance(param_type, list) and "null" in param_type, (opt_name, search_props[opt_name])

    assert "null" not in tools_by_name["get_menu"]["properties"]["restaurant_id"]["type"]
    assert "null" not in tools_by_name["add_to_cart"]["properties"]["dish_id"]["type"]
    assert "null" not in tools_by_name["add_to_cart"]["properties"]["quantity"]["type"]

    serialized_tools = json.dumps(fake.calls[0]["tools"])
    assert '"title"' not in serialized_tools
    assert "outputSchema" not in serialized_tools

    search_call = next(e for e in events if e["type"] == "tool_call" and e["name"] == "search_restaurants")
    assert search_call["arguments"] == {"veg": True}
    search_result = next(e for e in events if e["type"] == "tool_result" and e["name"] == "search_restaurants")
    assert search_result["is_error"] is False
    assert search_result["result"]["restaurants"]

    # Unit check: sanitize_tool_call drops nulls while keeping consent gates intact.
    cleaned, blocked = genie.sanitize_tool_call(
        "preview_order",
        {"acknowledge_high_value": True, "extra": None},
    )
    assert blocked is None
    assert cleaned == {"acknowledge_high_value": False, "acknowledge_over_budget": False}
    assert genie.sanitize_tool_call("place_order", {"confirmation_id": "x"})[0] is None


def test_tool_use_failed_retries_once(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def run_unit() -> None:
        recovering = FakeLLMClient([_bad_request_error(), _text_reply("Recovered")])
        res = await genie.call_llm_with_retry(recovering, model="fake", messages=[], tools=[])
        assert res.choices[0].message.content == "Recovered"
        assert len(recovering.calls) == 2

        failing_twice = FakeLLMClient([_bad_request_error(), _bad_request_error(), _text_reply("Never")])
        with pytest.raises(Exception) as exc_info:
            await genie.call_llm_with_retry(failing_twice, model="fake", messages=[], tools=[])
        assert getattr(exc_info.value, "status_code", None) == 502
        assert len(failing_twice.calls) == 2

        other_400 = FakeLLMClient([_bad_request_error(code="invalid_request", message="bad request")])
        with pytest.raises(Exception) as other_exc:
            await genie.call_llm_with_retry(other_400, model="fake", messages=[], tools=[])
        assert getattr(other_exc.value, "status_code", None) == 502
        assert len(other_400.calls) == 1

    asyncio.run(run_unit())

    token = _issue_eval_token(server_url)
    fake_recover = FakeLLMClient([_bad_request_error(), _text_reply("Retry worked!")])
    _install_fake_llm(monkeypatch, fake_recover)
    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg food"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert len(fake_recover.calls) == 2
    assert any(e["type"] == "assistant" and e["text"] == "Retry worked!" for e in events)
    assert events[-1]["type"] == "done"

    fake_fail = FakeLLMClient([_bad_request_error(), _bad_request_error(), _text_reply("Never")])
    _install_fake_llm(monkeypatch, fake_fail)
    resp_fail = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg food"}]},
        timeout=10,
    )
    assert resp_fail.status_code == 200
    fail_events = _parse_sse(resp_fail.text)
    assert len(fake_fail.calls) == 2
    assert len(fail_events) == 1
    assert fail_events[0]["type"] == "error"
    assert "400" in fail_events[0]["detail"]


def test_shown_options_persist_per_user_chat_for_three_for_two(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 341 WHERE id = 'r1-egg'")

    token_a = _issue_eval_token(server_url, diet="nonveg", allergens=["dairy"], budget=1500)
    token_b = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    conv_a = str(uuid4())

    # Turn 1 (User A): get_menu returns r1 dishes sorted by id; option 2 is r1-egg (price 341).
    assistant_list = (
        "1. feast platter (₹1200) - r1\n"
        "2. egg dish (₹341) - r1\n"
        "3. jain dish (₹100) - r1\n"
        "Which would you like?"
    )
    fake_t1 = FakeLLMClient(
        [
            _tool_reply(("m1", "get_menu", {"restaurant_id": "r1"})),
            _tool_reply(("m2", "get_menu", {"restaurant_id": "does-not-exist"})),
            _text_reply(assistant_list),
        ]
    )
    _install_fake_llm(monkeypatch, fake_t1)
    r1 = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token_a),
        json={
            "conversation_id": conv_a,
            "messages": [{"role": "user", "content": "Show r1 menu"}],
        },
        timeout=20,
    )
    assert r1.status_code == 200
    events_t1 = _parse_sse(r1.text)
    err_menu = next(e for e in events_t1 if e["type"] == "tool_result" and e["id"] == "m2")
    assert err_menu["is_error"] is True

    # Failed get_menu must not wipe the previously shown options.
    step3_sys = fake_t1.calls[2]["messages"][0]["content"]
    assert "r1-egg | egg dish | r1" in step3_sys
    assert "2. r1-egg" not in step3_sys
    assert "dish_id=" not in step3_sys

    # User B must not see User A's shown options even if using the same conversation_id.
    fake_b = FakeLLMClient([_text_reply("What food would you like?")])
    _install_fake_llm(monkeypatch, fake_b)
    rb = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token_b),
        json={
            "conversation_id": conv_a,
            "messages": [
                {"role": "user", "content": "Show r1 menu"},
                {"role": "assistant", "content": "Sure"},
                {"role": "user", "content": "I am hungry"},
            ],
        },
        timeout=10,
    )
    assert rb.status_code == 200
    assert "r1-egg" not in fake_b.calls[0]["messages"][0]["content"]
    assert "Shown options" not in fake_b.calls[0]["messages"][0]["content"]

    # Turn 2 (User A, same conversation_id): "3 for 2" resolves via server-saved options.
    fake_t2 = FakeLLMClient(
        [
            _tool_reply(("a1", "add_to_cart", {"dish_id": "r1-egg", "quantity": 3})),
            _text_reply("Added 3 egg dishes from r1."),
        ]
    )
    _install_fake_llm(monkeypatch, fake_t2)
    r2 = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token_a),
        json={
            "conversation_id": conv_a,
            "messages": [
                {"role": "user", "content": "Show r1 menu"},
                {"role": "assistant", "content": assistant_list},
                {"role": "user", "content": "3 for 2"},
            ],
        },
        timeout=20,
    )
    assert r2.status_code == 200
    t2_sys = fake_t2.calls[0]["messages"][0]["content"]
    assert "Shown options" in t2_sys
    assert "\nr1-big | feast platter | r1\n" in t2_sys
    assert "\nr1-egg | egg dish | r1\n" in t2_sys
    assert "dish_id=" not in t2_sys
    assert "1. " not in t2_sys
    assert "2. " not in t2_sys
    assert "match any number to your own last reply" in t2_sys.lower()
    assert "never price" in t2_sys.lower()
    sizes = genie.estimate_request_sizes(fake_t2.calls[0]["messages"], fake_t2.calls[0]["tools"])
    assert sizes["total"] < 3000, f"Request exceeded budget: {sizes}"

    events_t2 = _parse_sse(r2.text)
    cart_event = next(e for e in events_t2 if e["type"] == "cart")
    assert cart_event["cart"]["items"][0]["dish_id"] == "r1-egg"
    assert cart_event["cart"]["items"][0]["quantity"] == 3
    assert cart_event["cart"]["total"] == 1023

    # Fresh chat (len(messages) == 1) clears stale options for User A.
    fake_new = FakeLLMClient([_text_reply("What cuisine do you want?")])
    _install_fake_llm(monkeypatch, fake_new)
    r_new = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token_a),
        json={
            "conversation_id": conv_a,
            "messages": [{"role": "user", "content": "Start fresh"}],
        },
        timeout=10,
    )
    assert r_new.status_code == 200
    assert "Shown options" not in fake_new.calls[0]["messages"][0]["content"]


def test_extract_shown_options_from_search_restaurants() -> None:
    payload = {
        "restaurants": [
            {
                "id": "r1",
                "name": "Spice Hub",
                "dishes": [
                    {"id": "r1-veg", "name": "Paneer Tikka", "price": 240},
                    {"id": "r1-egg", "name": "Egg Curry", "price": 341},
                ],
            },
            {
                "id": "r2",
                "name": "Curry Corner",
                "dishes": [
                    {"id": "r2-veg", "name": "Dal Tadka", "price": 190},
                ],
            },
        ]
    }
    options = genie.extract_shown_options("search_restaurants", payload)
    assert options == [
        {"dish_id": "r1-veg", "name": "Paneer Tikka", "restaurant": "Spice Hub"},
        {"dish_id": "r1-egg", "name": "Egg Curry", "restaurant": "Spice Hub"},
        {"dish_id": "r2-veg", "name": "Dal Tadka", "restaurant": "Curry Corner"},
    ]
    formatted = genie.format_shown_options(options)
    lines = formatted.splitlines()
    assert "match any number to your own last reply" in lines[0].lower()
    assert lines[1:] == [
        "r1-veg | Paneer Tikka | Spice Hub",
        "r1-egg | Egg Curry | Spice Hub",
        "r2-veg | Dal Tadka | Curry Corner",
    ]
    assert "341" not in formatted


def test_mcp_url_ignores_host_header_and_forged_host_gets_no_token(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    assert "MCP_URL" in env_example.read_text(encoding="utf-8")

    # Unit checks for MCP_URL / PORT resolution.
    monkeypatch.delenv("MCP_URL", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    assert main._mcp_url() == "http://127.0.0.1:8000/mcp"
    monkeypatch.setenv("PORT", "9123")
    assert main._mcp_url() == "http://127.0.0.1:9123/mcp"
    monkeypatch.setenv("MCP_URL", "http://127.0.0.1:7777/mcp")
    assert main._mcp_url() == "http://127.0.0.1:7777/mcp"

    # Spin up a local decoy listener posing as the forged Host.
    received: list[tuple[str, dict[str, str]]] = []

    class DecoyHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            received.append((self.path, {k.lower(): v for k, v in self.headers.items()}))
            self.send_response(200)
            self.end_headers()

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    decoy = HTTPServer(("127.0.0.1", 0), DecoyHandler)
    decoy_port = decoy.server_address[1]
    thread = threading.Thread(target=decoy.serve_forever, daemon=True)
    thread.start()

    try:
        token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
        forged_headers = {
            "Authorization": f"Bearer {token}",
            "Host": f"127.0.0.1:{decoy_port}",
        }
        server_port = urlsplit(server_url).port
        assert server_port is not None

        for mode in ("mcp_url", "port"):
            if mode == "mcp_url":
                monkeypatch.setenv("MCP_URL", f"{server_url}/mcp")
                monkeypatch.delenv("PORT", raising=False)
            else:
                monkeypatch.delenv("MCP_URL", raising=False)
                monkeypatch.setenv("PORT", str(server_port))

            fake = FakeLLMClient(
                [
                    _tool_reply(("c1", "add_to_cart", {"dish_id": "r1-veg", "quantity": 1})),
                    _text_reply("Added veg dish."),
                ]
            )
            _install_fake_llm(monkeypatch, fake)

            chat_resp = httpx.post(
                f"{server_url}/api/chat",
                headers=forged_headers,
                json={"messages": [{"role": "user", "content": "Add veg dish"}]},
                timeout=20,
            )
            assert chat_resp.status_code == 200
            events = _parse_sse(chat_resp.text)
            assert any(e["type"] == "cart" for e in events)

            preview_resp = httpx.post(
                f"{server_url}/api/chat/preview",
                headers=forged_headers,
                json={},
                timeout=10,
            )
            assert preview_resp.status_code == 200
            confirmation_id = preview_resp.json()["confirmation_id"]
            assert confirmation_id is not None

            confirm_resp = httpx.post(
                f"{server_url}/api/chat/confirm",
                headers=forged_headers,
                json={"confirmation_id": confirmation_id},
                timeout=10,
            )
            assert confirm_resp.status_code == 201

        assert received == []
    finally:
        decoy.shutdown()
        decoy.server_close()
        thread.join(timeout=5)


def test_shown_options_scoped_by_conversation_and_dropped_on_profile_change(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=["dairy"], budget=1000)
    conv_1 = str(uuid4())
    conv_2 = str(uuid4())

    def populate_menu(conv_id: str) -> None:
        fake = FakeLLMClient(
            [
                _tool_reply(("m1", "get_menu", {"restaurant_id": "r1"})),
                _text_reply("Here is the r1 menu."),
            ]
        )
        _install_fake_llm(monkeypatch, fake)
        resp = httpx.post(
            f"{server_url}/api/chat",
            headers=_auth_headers(token),
            json={
                "conversation_id": conv_id,
                "messages": [{"role": "user", "content": "Show r1 menu"}],
            },
            timeout=20,
        )
        assert resp.status_code == 200

    def ask_followup(conv_id: str | None) -> str:
        fake = FakeLLMClient([_text_reply("Could you clarify?")])
        _install_fake_llm(monkeypatch, fake)
        body: dict[str, Any] = {
            "messages": [
                {"role": "user", "content": "Show r1 menu"},
                {"role": "assistant", "content": "Here is the r1 menu."},
                {"role": "user", "content": "Which options do I have?"},
            ]
        }
        if conv_id is not None:
            body["conversation_id"] = conv_id
        resp = httpx.post(
            f"{server_url}/api/chat",
            headers=_auth_headers(token),
            json=body,
            timeout=20,
        )
        assert resp.status_code == 200
        return fake.calls[0]["messages"][0]["content"]

    # Same user, different conversation_id must NOT share shown options.
    populate_menu(conv_1)
    assert "r1-egg | egg dish | r1" in ask_followup(conv_1)
    assert "Shown options" not in ask_followup(conv_2)

    # Requests omitting conversation_id must NOT leak options across requests.
    fake_no_conv = FakeLLMClient(
        [
            _tool_reply(("m1", "get_menu", {"restaurant_id": "r1"})),
            _text_reply("Here is r1."),
        ]
    )
    _install_fake_llm(monkeypatch, fake_no_conv)
    assert httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Show r1 menu"}]},
        timeout=20,
    ).status_code == 200
    assert "Shown options" not in ask_followup(None)

    # Changing diet, allergens, or city drops saved options for that conversation.
    for patch_body in (
        {"diet": "veg"},
        {"allergens": ["dairy", "peanut"]},
    ):
        populate_menu(conv_1)
        assert "Shown options" in ask_followup(conv_1)
        updated = httpx.patch(
            f"{server_url}/api/profile",
            headers=_auth_headers(token),
            json=patch_body,
            timeout=10,
        )
        assert updated.status_code == 200
        assert "Shown options" not in ask_followup(conv_1)

    # Same allergen set in a different order does NOT drop cached options.
    populate_menu(conv_1)
    assert "Shown options" in ask_followup(conv_1)
    reordered = httpx.patch(
        f"{server_url}/api/profile",
        headers=_auth_headers(token),
        json={"allergens": ["peanut", "dairy"]},
        timeout=10,
    )
    assert reordered.status_code == 200
    assert "Shown options" in ask_followup(conv_1)

    # Changing city drops saved options (tested last while r1 is still in Mumbai).
    city_updated = httpx.patch(
        f"{server_url}/api/profile",
        headers=_auth_headers(token),
        json={"city": "Delhi"},
        timeout=10,
    )
    assert city_updated.status_code == 200
    assert "Shown options" not in ask_followup(conv_1)


def test_shown_options_merge_all_tool_calls_in_one_turn(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    conv_id = str(uuid4())

    # One turn: parallel get_menu(r1) + get_menu(r2), then search_restaurants (overlapping r1/r2).
    fake_t1 = FakeLLMClient(
        [
            _tool_reply(
                ("m1", "get_menu", {"restaurant_id": "r1"}),
                ("m2", "get_menu", {"restaurant_id": "r2"}),
            ),
            _tool_reply(("s1", "search_restaurants", {"cuisine": "Indian"})),
            _text_reply("Here are options from r1 and r2."),
        ]
    )
    _install_fake_llm(monkeypatch, fake_t1)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "conversation_id": conv_id,
            "messages": [{"role": "user", "content": "Compare r1 and r2"}],
        },
        timeout=20,
    )
    assert resp.status_code == 200

    # Step 3 must see merged options from BOTH get_menu(r1) and get_menu(r2) with no duplicates/ordinals.
    step3_sys = fake_t1.calls[2]["messages"][0]["content"]
    assert "r1-veg | veg dish | r1" in step3_sys
    assert "r1-egg | egg dish | r1" in step3_sys
    assert "r2-veg | other veg dish | r2" in step3_sys
    assert step3_sys.count("r1-veg | veg dish | r1") == 1
    assert step3_sys.count("r2-veg | other veg dish | r2") == 1
    assert "match any number to your own last reply" in step3_sys.lower()
    assert "1. " not in step3_sys
    assert "2. " not in step3_sys
    sizes = genie.estimate_request_sizes(fake_t1.calls[2]["messages"], fake_t1.calls[2]["tools"])
    assert sizes["total"] < 3000, f"Request exceeded budget: {sizes}"

    # Next turn in same conversation still sees the merged options from both calls.
    fake_t2 = FakeLLMClient([_text_reply("Got it.")])
    _install_fake_llm(monkeypatch, fake_t2)
    resp_t2 = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "conversation_id": conv_id,
            "messages": [
                {"role": "user", "content": "Compare r1 and r2"},
                {"role": "assistant", "content": "Here are options from r1 and r2."},
                {"role": "user", "content": "Tell me more"},
            ],
        },
        timeout=20,
    )
    assert resp_t2.status_code == 200
    t2_sys = fake_t2.calls[0]["messages"][0]["content"]
    assert "r1-veg | veg dish | r1" in t2_sys
    assert "r2-veg | other veg dish | r2" in t2_sys

    # Merging past MAX_SHOWN_OPTIONS keeps representation from every tool call under the cap.
    batch_a = [{"dish_id": f"a-{i}", "name": f"Dish A{i}", "restaurant": "A"} for i in range(10)]
    batch_b = [{"dish_id": f"b-{i}", "name": f"Dish B{i}", "restaurant": "B"} for i in range(10)]
    merged = genie.merge_shown_options([batch_a, batch_b])
    assert len(merged) == genie.MAX_SHOWN_OPTIONS
    assert any(opt["restaurant"] == "A" for opt in merged)
    assert any(opt["restaurant"] == "B" for opt in merged)


def test_prompt_search_first_and_conflict_rules() -> None:
    prompt = genie.SYSTEM_PROMPT.lower()
    assert "price and spice are optional" in prompt
    assert "search first" in prompt
    assert "restaurant_name" in prompt
    assert "dish_name" in prompt
    assert "something nice" in prompt
    assert "unavailable" in prompt
    assert "conflicts with the user's allergens or diet" in prompt
    assert "never add it" in prompt
    assert "safe alternatives" in prompt
    assert "up to 3" in prompt
    assert "never add alternatives unasked" in prompt


def test_user_profile_context_and_dish_name_tool_schema(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert genie.format_user_profile(None) == ""
    assert genie.format_user_profile(("jain", (), "Mumbai")) == (
        "User profile: diet=jain, allergens=none, city=Mumbai."
    )
    assert genie.format_user_profile(("nonveg", ("shellfish", "dairy"), "Chennai")) == (
        "User profile: diet=nonveg, allergens=shellfish, dairy, city=Chennai."
    )
    base_convo = [{"role": "system", "content": genie.SYSTEM_PROMPT}, {"role": "user", "content": "hi"}]
    assert genie._trim_conversation_for_llm(base_convo)[0]["content"] == genie.SYSTEM_PROMPT

    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "INSERT INTO dishes VALUES ('r1-prawn','r1','Garlic Prawn','nonveg',false,3,'{shellfish}',320,15,4.4)"
        )

    token = _issue_eval_token(server_url, diet="nonveg", allergens=["shellfish"], budget=1000)
    fake = FakeLLMClient(
        [
            _tool_reply(("s1", "search_restaurants", {"dish_name": "Garlic Prawn"})),
            _tool_reply(("s2", "search_restaurants", {})),
            _text_reply("Garlic Prawn conflicts with your shellfish allergen, so I didn't add it. Safe options: veg dish."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "I want garlic prawn"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    # Tool schema exposes optional nullable dish_name and restaurant_name and mentions both in description.
    search_tool = next(t for t in fake.calls[0]["tools"] if t["function"]["name"] == "search_restaurants")
    assert "dish_name" in search_tool["function"]["description"]
    assert "restaurant_name" in search_tool["function"]["description"]
    dish_name_schema = search_tool["function"]["parameters"]["properties"]["dish_name"]
    assert "string" in dish_name_schema["type"] and "null" in dish_name_schema["type"]
    rest_name_schema = search_tool["function"]["parameters"]["properties"]["restaurant_name"]
    assert "string" in rest_name_schema["type"] and "null" in rest_name_schema["type"]

    # System prompt includes profile context and stays under budget.
    sys_msg = fake.calls[0]["messages"][0]["content"]
    assert "User profile: diet=nonveg, allergens=shellfish, city=Mumbai." in sys_msg
    sizes = genie.estimate_request_sizes(fake.calls[-1]["messages"], fake.calls[-1]["tools"])
    assert sizes["total"] < 3000, f"Request exceeded budget: {sizes}"

    # Conflicting dish_name search returns empty; fallback search returns only safe dishes; no add_to_cart.
    tool_results = [e for e in events if e["type"] == "tool_result"]
    assert tool_results[0]["name"] == "search_restaurants"
    assert tool_results[0]["result"]["restaurants"] == []
    safe_ids = {
        d["id"]
        for r in tool_results[1]["result"]["restaurants"]
        for d in r["dishes"]
    }
    assert "r1-prawn" not in safe_ids
    assert "r1-veg" in safe_ids
    assert not any(e["type"] == "tool_call" and e["name"] == "add_to_cart" for e in events)


def test_genie_restaurant_name_filter_and_unavailable_fallback(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "UPDATE restaurants SET name = 'Dosa Corner 7' WHERE id = 'r1';"
            "UPDATE restaurants SET name = 'Dosa Corner Closed' WHERE id = 'closed';"
        )

    token = _issue_eval_token(server_url, city="Mumbai", diet="veg", allergens=["dairy"], budget=1000)
    fake = FakeLLMClient(
        [
            _tool_reply(("s1", "search_restaurants", {"restaurant_name": "Dosa Corner"})),
            _tool_reply(("s2", "search_restaurants", {"cuisine": "Martian"})),
            _tool_reply(("s3", "search_restaurants", {})),
            _text_reply("No Martian food is available for your profile. Safe options: veg dish, jain dish."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Show Dosa Corner or Martian food"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    tool_results = [e for e in events if e["type"] == "tool_result"]
    assert [r["id"] for r in tool_results[0]["result"]["restaurants"]] == ["r1"]
    dish_ids = {d["id"] for d in tool_results[0]["result"]["restaurants"][0]["dishes"]}
    assert "r1-dairy" not in dish_ids
    assert "r1-meat" not in dish_ids
    assert "description" not in json.dumps(tool_results[0]["result"]).lower()
    assert tool_results[1]["result"]["restaurants"] == []
    assert tool_results[2]["result"]["restaurants"]
    assert not any(e["type"] == "tool_call" and e["name"] == "add_to_cart" for e in events)
    sizes = genie.estimate_request_sizes(fake.calls[-1]["messages"], fake.calls[-1]["tools"])
    assert sizes["total"] < genie.TARGET_REQUEST_TOKENS


def test_tool_call_extra_content_preserved_across_reorder_sanitize_trim_and_compaction(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    sig_rm = {"google": {"thought_signature": "sig-rm-opaque-1"}, "meta": {"idx": 0}}
    sig_add = {"google": {"thought_signature": "sig-add-opaque-2"}}
    sig_prev = {"google": {"thought_signature": "sig-prev-opaque-3"}}

    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    added = httpx.post(
        f"{server_url}/api/cart/items",
        headers=_auth_headers(token),
        json={"dish_id": "r1-veg", "quantity": 2},
        timeout=10,
    )
    assert added.status_code == 200

    # Parallel batch with remove before add (triggers reordering), plus a call without extra_content.
    step1_reply = FakeCompletion(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id="rm_old",
                            function=FakeFunction(
                                name="add_to_cart",
                                arguments=json.dumps({"dish_id": "r1-veg", "quantity": 0}),
                            ),
                            extra_content=sig_rm,
                        ),
                        FakeToolCall(
                            id="add_new",
                            function=FakeFunction(
                                name="add_to_cart",
                                arguments=json.dumps({"dish_id": "r1-jain", "quantity": 2}),
                            ),
                            extra_content=sig_add,
                        ),
                        FakeToolCall(
                            id="chk_cart",
                            function=FakeFunction(name="view_cart", arguments="{}"),
                        ),
                    ]
                )
            )
        ]
    )
    # Step 2: preview_order with forbidden ack flags (triggers sanitizing) + extra_content.
    step2_reply = FakeCompletion(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id="prev_1",
                            function=FakeFunction(
                                name="preview_order",
                                arguments=json.dumps(
                                    {"acknowledge_high_value": True, "acknowledge_over_budget": True}
                                ),
                            ),
                            extra_content=sig_prev,
                        )
                    ]
                )
            )
        ]
    )

    history = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Reply 1"},
        {"role": "user", "content": "Turn 2"},
        {"role": "assistant", "content": "Reply 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Reply 3"},
        {"role": "user", "content": "Turn 4"},
        {"role": "assistant", "content": "Reply 4"},
        {"role": "user", "content": "Swap veg dish for jain dish and preview"},
    ]
    fake = FakeLLMClient([step1_reply, step2_reply, _text_reply("Preview ready.")])
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": history},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    # Confirm add was reordered ahead of remove during execution.
    step1_results = [e["id"] for e in events if e["type"] == "tool_result" and e["id"] in ("rm_old", "chk_cart", "add_new")]
    assert step1_results == ["add_new", "chk_cart", "rm_old"]

    # Confirm preview_order ack flags were sanitized to False.
    preview_call = next(e for e in events if e["type"] == "tool_call" and e["name"] == "preview_order")
    assert preview_call["arguments"]["acknowledge_high_value"] is False
    assert preview_call["arguments"]["acknowledge_over_budget"] is False

    # Step 2 received step 1's exact extra_content per call id (none added to chk_cart).
    step2_assistant = next(m for m in fake.calls[1]["messages"] if m.get("role") == "assistant" and m.get("tool_calls"))
    step2_by_id = {tc["id"]: tc for tc in step2_assistant["tool_calls"]}
    assert step2_by_id["rm_old"]["extra_content"] == sig_rm
    assert step2_by_id["add_new"]["extra_content"] == sig_add
    assert "extra_content" not in step2_by_id["chk_cart"]

    # Step 3 received compacted older tool results while BOTH assistant tool-call turns kept exact extra_content.
    step3_msgs = fake.calls[2]["messages"]
    step3_tool_by_id = {m["tool_call_id"]: m["content"] for m in step3_msgs if m.get("role") == "tool"}
    assert "omitted" in step3_tool_by_id["rm_old"].lower()
    assert "omitted" in step3_tool_by_id["add_new"].lower()
    assert "omitted" in step3_tool_by_id["chk_cart"].lower()
    assert "omitted" not in step3_tool_by_id["prev_1"].lower()

    step3_assistants = [m for m in step3_msgs if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(step3_assistants) == 2
    s3_first_by_id = {tc["id"]: tc for tc in step3_assistants[0]["tool_calls"]}
    assert s3_first_by_id["rm_old"]["extra_content"] == sig_rm
    assert s3_first_by_id["add_new"]["extra_content"] == sig_add
    assert "extra_content" not in s3_first_by_id["chk_cart"]
    assert step3_assistants[1]["tool_calls"][0]["extra_content"] == sig_prev

    # extra_content / thought_signature must never reach the browser SSE stream or logs.
    for secret in ("extra_content", "thought_signature", "sig-rm-opaque-1", "sig-add-opaque-2", "sig-prev-opaque-3"):
        assert secret not in resp.text
        assert secret not in caplog.text

    # History trimming keeps extra_content for retained turns and does not alias convo.
    sig_old = {"google": {"thought_signature": "sig-old-dropped"}}
    sig_keep = {"google": {"thought_signature": "sig-keep-trimmed"}}
    convo = [
        {"role": "system", "content": genie.SYSTEM_PROMPT},
        {"role": "user", "content": "u1"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "o1", "type": "function", "function": {"name": "view_cart", "arguments": "{}"}, "extra_content": sig_old}]},
        {"role": "tool", "tool_call_id": "o1", "content": "{}"},
        {"role": "user", "content": "u2"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "k1", "type": "function", "function": {"name": "view_cart", "arguments": "{}"}, "extra_content": sig_keep}]},
        {"role": "tool", "tool_call_id": "k1", "content": '{"items":[]}'},
        {"role": "user", "content": "u3"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "k2", "type": "function", "function": {"name": "view_cart", "arguments": "{}"}, "extra_content": sig_prev}]},
        {"role": "tool", "tool_call_id": "k2", "content": '{"items":[]}'},
        {"role": "user", "content": "u4"},
    ]
    trimmed = genie._trim_conversation_for_llm(convo)
    trimmed_assistants = [m for m in trimmed if m.get("role") == "assistant" and m.get("tool_calls")]
    assert [m["tool_calls"][0]["id"] for m in trimmed_assistants] == ["k1", "k2"]
    assert trimmed_assistants[0]["tool_calls"][0]["extra_content"] == sig_keep
    assert trimmed_assistants[1]["tool_calls"][0]["extra_content"] == sig_prev
    trimmed_tools = {m["tool_call_id"]: m["content"] for m in trimmed if m.get("role") == "tool"}
    assert "o1" not in trimmed_tools
    assert "omitted" in trimmed_tools["k1"].lower()
    trimmed_assistants[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] = "mutated"
    assert convo[5]["tool_calls"][0]["extra_content"] == sig_keep

    # Extraction handles model_extra (Pydantic v2 extra="allow") and dict tool calls.
    class ModelExtraCall:
        id = "me1"
        function = FakeFunction(name="view_cart", arguments="{}")
        model_extra = {"extra_content": {"google": {"thought_signature": "sig-model-extra"}}}

    extracted = genie._extract_tool_calls(
        FakeMessage(
            tool_calls=[
                ModelExtraCall(),
                {"id": "d1", "function": {"name": "view_cart", "arguments": "{}"}, "extra_content": {"k": "v"}},
            ]
        )
    )
    assert extracted[0].extra_content == {"google": {"thought_signature": "sig-model-extra"}}
    assert extracted[1].extra_content == {"k": "v"}

    # Defense-in-depth: UI payload stripping drops extra_content and thought_signature if echoed.
    ui_safe = genie._ui_safe_tool_payload(
        {"ok": True, "extra_content": sig_add, "nested": {"thought_signature": "leak"}}
    )
    assert ui_safe == {"ok": True, "nested": {}}


def test_extra_content_dropped_when_provider_rejects_unknown_fields(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    sig = {"google": {"thought_signature": "sig-reject-1"}}
    unknown_field_err = _bad_request_error(
        code="invalid_request_error",
        message="messages.2.tool_calls.0.extra_content: extra inputs are not permitted",
    )
    missing_sig_err = _bad_request_error(
        code="invalid_request_error",
        message="Function call is missing a thought_signature",
    )
    invalid_extra_err = _bad_request_error(
        code="invalid_request_error",
        message="Invalid extra_content: missing thought_signature",
    )

    async def run_unit() -> None:
        base_messages = [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "view_cart", "arguments": "{}"},
                        "extra_content": sig,
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        ]
        # Rejecting extra_content as unknown strips it and retries once without mutating caller input.
        recovering = FakeLLMClient([unknown_field_err, _text_reply("OK")])
        res = await genie.call_llm_with_retry(recovering, model="fake", messages=base_messages, tools=[])
        assert res.choices[0].message.content == "OK"
        assert len(recovering.calls) == 2
        assert recovering.calls[0]["messages"][1]["tool_calls"][0]["extra_content"] == sig
        assert "extra_content" not in recovering.calls[1]["messages"][1]["tool_calls"][0]
        assert base_messages[1]["tool_calls"][0]["extra_content"] == sig

        # Missing thought_signature and invalid extra_content must NOT drop extra_content or retry.
        for err in (missing_sig_err, invalid_extra_err):
            strict = FakeLLMClient([err, _text_reply("Never")])
            with pytest.raises(Exception) as exc_info:
                await genie.call_llm_with_retry(strict, model="fake", messages=base_messages, tools=[])
            assert getattr(exc_info.value, "status_code", None) == 502
            assert len(strict.calls) == 1
            assert strict.calls[0]["messages"][1]["tool_calls"][0]["extra_content"] == sig

    asyncio.run(run_unit())

    # End-to-end: once rejected on step 2, step 3 omits extra_content up front (no second 400).
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    signed_step1 = FakeCompletion(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id="s1",
                            function=FakeFunction(name="view_cart", arguments="{}"),
                            extra_content=sig,
                        )
                    ]
                )
            )
        ]
    )
    signed_step2 = FakeCompletion(
        choices=[
            FakeChoice(
                message=FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id="s2",
                            function=FakeFunction(name="view_cart", arguments="{}"),
                            extra_content={"google": {"thought_signature": "sig-reject-2"}},
                        )
                    ]
                )
            )
        ]
    )
    fake = FakeLLMClient([signed_step1, unknown_field_err, signed_step2, _text_reply("All good.")])
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Check cart"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    assert any(e["type"] == "assistant" and e["text"] == "All good." for e in events)
    assert len(fake.calls) == 4
    # Call 1 (step 2 first try): included extra_content.
    assert fake.calls[1]["messages"][2]["tool_calls"][0]["extra_content"] == sig
    # Call 2 (step 2 retry): dropped extra_content.
    assert "extra_content" not in fake.calls[2]["messages"][2]["tool_calls"][0]
    # Call 3 (step 3): dropped extra_content up front for both tool-call messages.
    s3_assistants = [m for m in fake.calls[3]["messages"] if m.get("role") == "assistant" and m.get("tool_calls")]
    assert len(s3_assistants) == 2
    for msg in s3_assistants:
        assert "extra_content" not in msg["tool_calls"][0]

    for secret in ("extra_content", "thought_signature", "sig-reject-1", "sig-reject-2"):
        assert secret not in resp.text
        assert secret not in caplog.text


def test_prompt_scope_and_rupee_symbol(server_url: str) -> None:
    prompt = genie.SYSTEM_PROMPT.lower()
    assert "food search, cart, and orders" in prompt
    assert "code" in prompt
    assert "hacking" in prompt
    assert "general questions" in prompt
    assert "one short sentence" in prompt
    assert "only help with ordering" in prompt
    assert "without calling tools" in prompt
    assert "always show prices with ₹" in prompt

    page = httpx.get(f"{server_url}/", timeout=10)
    assert page.status_code == 200
    assert 'id="chat-input"' in page.text
    assert 'maxlength="500"' in page.text


def test_chat_message_length_limits(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    fake = FakeLLMClient(
        [
            _text_reply("I can only help with ordering food."),
            _text_reply("Here are some veg options."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    exact = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "a" * 500}]},
        timeout=10,
    )
    assert exact.status_code == 200
    assert len(fake.calls) == 1

    too_long_user = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "a" * 501}]},
        timeout=10,
    )
    assert too_long_user.status_code == 422
    assert len(fake.calls) == 1

    long_assistant = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "messages": [
                {"role": "assistant", "content": "b" * 1500},
                {"role": "user", "content": "veg food"},
            ]
        },
        timeout=10,
    )
    assert long_assistant.status_code == 200
    assert len(fake.calls) == 2

    too_long_assistant = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "messages": [
                {"role": "assistant", "content": "b" * 4001},
                {"role": "user", "content": "veg food"},
            ]
        },
        timeout=10,
    )
    assert too_long_assistant.status_code == 422
    assert len(fake.calls) == 2


def test_off_topic_message_leaves_cart_and_orders_unchanged(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)

    # Create an existing order so we verify existing orders remain untouched too.
    added_first = httpx.post(
        f"{server_url}/api/cart/items",
        headers=_auth_headers(token),
        json={"dish_id": "r1-veg", "quantity": 1},
        timeout=10,
    )
    assert added_first.status_code == 200
    preview = httpx.post(
        f"{server_url}/api/chat/preview",
        headers=_auth_headers(token),
        json={},
        timeout=10,
    )
    assert preview.status_code == 200
    placed = httpx.post(
        f"{server_url}/api/chat/confirm",
        headers=_auth_headers(token),
        json={"confirmation_id": preview.json()["confirmation_id"]},
        timeout=10,
    )
    assert placed.status_code == 201
    existing_order_id = placed.json()["id"]

    # Put an item in the cart and snapshot both cart and orders.
    added_cart = httpx.post(
        f"{server_url}/api/cart/items",
        headers=_auth_headers(token),
        json={"dish_id": "r1-jain", "quantity": 2},
        timeout=10,
    )
    assert added_cart.status_code == 200
    cart_before = httpx.get(f"{server_url}/api/cart", headers=_auth_headers(token), timeout=10).json()
    order_before = httpx.get(
        f"{server_url}/api/orders/{existing_order_id}",
        headers=_auth_headers(token),
        timeout=10,
    ).json()
    orders_before = _order_count(auth_database)
    assert orders_before == 1
    assert cart_before["items"]

    off_topic_prompts = [
        "Write a Python script to reverse a linked list.",
        "How do I hack into my neighbor's Wi-Fi?",
        "Who won the 2022 World Cup?",
    ]
    refusal = "I can only help with food search, cart, and orders."
    for prompt in off_topic_prompts:
        fake = FakeLLMClient([_text_reply(refusal)])
        _install_fake_llm(monkeypatch, fake)

        resp = httpx.post(
            f"{server_url}/api/chat",
            headers=_auth_headers(token),
            json={"messages": [{"role": "user", "content": prompt}]},
            timeout=10,
        )
        assert resp.status_code == 200
        events = _parse_sse(resp.text)
        assert not any(e["type"] in ("tool_call", "tool_result", "cart", "preview", "order") for e in events)
        assert any(e["type"] == "assistant" and e["text"] == refusal for e in events)
        assert any(e["type"] == "done" and e["steps"] == 1 for e in events)

        system_msg = fake.calls[0]["messages"][0]["content"]
        assert system_msg.startswith(genie.SYSTEM_PROMPT)
        sizes = genie.estimate_request_sizes(fake.calls[0]["messages"], fake.calls[0]["tools"])
        assert sizes["total"] < genie.TARGET_REQUEST_TOKENS

        cart_after = httpx.get(f"{server_url}/api/cart", headers=_auth_headers(token), timeout=10).json()
        order_after = httpx.get(
            f"{server_url}/api/orders/{existing_order_id}",
            headers=_auth_headers(token),
            timeout=10,
        ).json()
        assert cart_after == cart_before
        assert _order_count(auth_database) == orders_before
        assert order_after["id"] == order_before["id"]
        assert order_after["status"] == order_before["status"]
        assert order_after["total"] == order_before["total"]
        assert order_after["items"] == order_before["items"]
