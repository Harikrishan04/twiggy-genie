"""Tests for sentence-buffered SSE streaming, false-claim guard, and streamed tool calls."""

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
import pytest

from app import genie
from test_auth import auth_database  # noqa: F401
from test_genie import (  # noqa: F401
    _auth_headers,
    _install_fake_llm,
    _parse_sse,
    server_url,
)
from test_mcp import _issue_eval_token, mcp_catalog  # noqa: F401
from test_t09_t10 import _order_rows, _seed_cart, _user_id
from test_yes_confirm import _preview_turn


INDEX_HTML = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"


@dataclass
class FakeDeltaFunction:
    name: str | None = None
    arguments: str | None = None


@dataclass
class FakeDeltaToolCall:
    index: int
    id: str | None = None
    function: FakeDeltaFunction | None = None
    extra_content: Any = None
    model_extra: dict[str, Any] | None = None


@dataclass
class FakeDelta:
    content: str | None = None
    tool_calls: list[FakeDeltaToolCall] | None = None


@dataclass
class FakeStreamChoice:
    delta: FakeDelta


@dataclass
class FakeChunk:
    choices: list[FakeStreamChoice]


class FakeAsyncStream:
    def __init__(self, chunks: list[FakeChunk]) -> None:
        self._chunks = list(chunks)

    def __aiter__(self) -> AsyncIterator[FakeChunk]:
        return self._iterate()

    async def _iterate(self) -> AsyncIterator[FakeChunk]:
        for chunk in self._chunks:
            yield chunk


class StreamingFakeCompletions:
    def __init__(self, scripts: list[list[FakeChunk]]) -> None:
        self._scripts = list(scripts)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> FakeAsyncStream:
        self.calls.append(
            {
                "model": kwargs.get("model"),
                "stream": kwargs.get("stream"),
                "messages": json.loads(json.dumps(kwargs.get("messages", []))),
                "tools": json.loads(json.dumps(kwargs.get("tools", []))),
            }
        )
        if not self._scripts:
            raise AssertionError("Streaming fake LLM ran out of scripted responses")
        return FakeAsyncStream(self._scripts.pop(0))


class StreamingFakeLLMClient:
    def __init__(self, scripts: list[list[FakeChunk]]) -> None:
        self.chat = type("Chat", (), {"completions": StreamingFakeCompletions(scripts)})()

    @property
    def calls(self) -> list[dict[str, Any]]:
        return self.chat.completions.calls

    async def close(self) -> None:
        return None


def _text_chunk(text: str) -> FakeChunk:
    return FakeChunk(choices=[FakeStreamChoice(delta=FakeDelta(content=text))])


def _tool_chunk(*calls: FakeDeltaToolCall) -> FakeChunk:
    return FakeChunk(choices=[FakeStreamChoice(delta=FakeDelta(tool_calls=list(calls)))])


def test_stream_buffers_by_sentence_and_preserves_abbreviations_and_prices() -> None:
    buf = "1. Masala Dosa costs Rs. 199.50. "
    sentences, remainder = genie._pop_complete_sentences(buf)
    assert sentences == ["1. Masala Dosa costs Rs. 199.50. "]
    assert remainder == ""

    sentences, remainder = genie._pop_complete_sentences("First line\nSecond")
    assert sentences == []
    assert remainder == "First line\nSecond"

    sentences, remainder = genie._pop_complete_sentences("First line\n\nSecond\n")
    assert sentences == []
    assert remainder == "First line\n\nSecond\n"

    sentences, remainder = genie._pop_complete_sentences("First line.\nSecond")
    assert sentences == ["First line.\n"]
    assert remainder == "Second"


def test_stream_emits_sentence_deltas_and_final_assistant_event(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Here are "),
                _text_chunk("two options. "),
                _text_chunk("Price is ₹199.50. "),
                _text_chunk("Which one?"),
            ]
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "veg food"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    assert not fake.calls[0].get("stream")  # streaming is deliberately off

    events = _parse_sse(resp.text)
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == [
        "Here are two options. ",
        "Price is ₹199.50. ",
        "Which one?",
    ]
    assistants = [e for e in events if e["type"] == "assistant"]
    assert assistants == [
        {"type": "assistant", "text": "Here are two options. Price is ₹199.50. Which one?"}
    ]
    assert events[-1] == {"type": "done", "steps": 1, "limit_reached": False}


def test_false_claim_split_across_chunks_is_blocked(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    _seed_cart(server_url, token, "r1-veg", 1)

    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Your ord"),
                _text_chunk("er has be"),
                _text_chunk("en placed! "),
                _text_chunk("Enjoy your meal."),
            ]
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "haan"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == []
    assert "placed!" not in resp.text.lower()
    assert "enjoy your meal" not in resp.text.lower()

    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == [genie.NO_PENDING_PREVIEW_NOT_PLACED_REPLY]
    assert _order_rows(auth_database, uid) == []


def test_false_claim_split_across_chunks_at_end_without_trailing_space(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Sure! "),
                _text_chunk("Your order is "),
                _text_chunk("conf"),
                _text_chunk("irmed."),
            ]
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "ok"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == ["Sure! "]
    assert "confirmed" not in resp.text.lower()
    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == [genie.NO_PENDING_PREVIEW_NOT_PLACED_REPLY]


def test_false_claim_split_across_two_sentences(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url)
    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Done! "),
                _text_chunk("Boo"),
                _text_chunk("ked."),
            ]
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "book it"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == ["Done! "]
    assert "booked" not in resp.text.lower()
    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == [genie.NO_PENDING_PREVIEW_NOT_PLACED_REPLY]


def test_streamed_tool_call_assembly_and_extra_content_preserved(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level("INFO")
    sig_search = {"google": {"thought_signature": "sig-stream-search-1"}}
    sig_cart = {"google": {"thought_signature": "sig-stream-cart-2"}}

    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    fake = StreamingFakeLLMClient(
        [
            [
                # Empty choices chunk (like OpenAI usage/keepalive chunk) is safely skipped.
                FakeChunk(choices=[]),
                # Interleaved parallel tool calls split across chunks.
                _tool_chunk(
                    FakeDeltaToolCall(
                        index=0,
                        id="tc_search",
                        function=FakeDeltaFunction(name="search_", arguments='{"cuisine":'),
                        extra_content=sig_search,
                    ),
                    FakeDeltaToolCall(
                        index=1,
                        id="tc_cart",
                        function=FakeDeltaFunction(name="view_cart", arguments=""),
                    ),
                ),
                _tool_chunk(
                    FakeDeltaToolCall(
                        index=0,
                        function=FakeDeltaFunction(name="restaurants", arguments=' "Indian"}'),
                    ),
                    FakeDeltaToolCall(
                        index=1,
                        function=FakeDeltaFunction(arguments="{}"),
                        model_extra={"extra_content": sig_cart},
                    ),
                ),
            ],
            [
                _text_chunk("Found Indian options. "),
                _text_chunk("Your cart is empty."),
            ],
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "Indian food and check my cart"}]},
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    # Tool trace events stayed intact and executed both assembled calls.
    tool_calls = [e for e in events if e["type"] == "tool_call"]
    assert [(e["id"], e["name"], e["arguments"]) for e in tool_calls] == [
        ("tc_search", "search_restaurants", {"cuisine": "Indian"}),
        ("tc_cart", "view_cart", {}),
    ]
    tool_results = [e for e in events if e["type"] == "tool_result"]
    assert [e["id"] for e in tool_results] == ["tc_search", "tc_cart"]
    assert all(not e["is_error"] for e in tool_results)
    assert any(e["type"] == "cart" for e in events)

    # Step 2 streamed deltas and finalized assistant text.
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == ["Found Indian options. ", "Your cart is empty."]
    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == ["Found Indian options. Your cart is empty."]

    # Step 2 LLM request received exact Gemini extra_content for both tool calls.
    step2_assistant = next(
        m for m in fake.calls[1]["messages"] if m.get("role") == "assistant" and m.get("tool_calls")
    )
    by_id = {tc["id"]: tc for tc in step2_assistant["tool_calls"]}
    assert by_id["tc_search"]["extra_content"] == sig_search
    assert by_id["tc_cart"]["extra_content"] == sig_cart

    # Secrets never leak into browser SSE or logs.
    for secret in ("extra_content", "thought_signature", "sig-stream-search-1", "sig-stream-cart-2"):
        assert secret not in resp.text
        assert secret not in caplog.text


def test_streamed_preview_turn_keeps_python_reply_only(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)

    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Your order is "),
                _text_chunk("confirmed! "),
                _tool_chunk(
                    FakeDeltaToolCall(
                        index=0,
                        id="p1",
                        function=FakeDeltaFunction(name="preview_order", arguments="{}"),
                    )
                ),
            ],
            [
                _text_chunk("Order placed! "),
                _text_chunk("Enjoy your food."),
            ],
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "conversation_id": conv_id,
            "messages": [{"role": "user", "content": "preview my order"}],
        },
        timeout=20,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    assert [e for e in events if e["type"] == "delta"] == []
    assert "confirmed!" not in resp.text.lower()
    assert "placed!" not in resp.text.lower()

    preview = next(e["preview"] for e in events if e["type"] == "preview")
    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert len(assistants) == 1
    assert f"₹{preview['total']}" in assistants[0]
    assert str(preview["eta_minutes"]) in assistants[0]
    assert "not placed yet" in assistants[0].lower()
    assert _order_rows(auth_database, uid) == []


@pytest.mark.parametrize(
    "chunks",
    [
        ["Your order\n", "is confirmed!"],
        ["Your order\n", "has been\n", "placed."],
        ["Your order\n", "has been\n", "placed!\n", "Enjoy."],
        ["I've placed\n", "your order.\n"],
        ["Order\n", "confirmed.\n"],
        ["Your order\n", "is now\n", "confirmed. ", "Enjoy."],
        ["Your order ", "\nhas ", "been\n", "placed! ", "Enjoy."],
        ["Done! ", "Your order\n", "has been\n", "placed."],
        ["Great! ", "Your order\n", "is\n", "confirmed!"],
        ["Done!\n", "Your order\n", "is\n", "booked."],
        ["Order #123\n", "has been\n", "successfully\n", "placed."],
        ["Sure! Your order is confirmed. ", "Enjoy your meal."],
        ["Order ", "is ", "conf", "irmed!\n", "Enjoy."],
        ["Your order ", "is already ", "submitted. "],
    ],
)
def test_false_claim_newline_and_multi_piece_chunks_never_emit_claim_delta(
    server_url: str,
    mcp_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
    chunks: list[str],
) -> None:
    token = _issue_eval_token(server_url)
    fake = StreamingFakeLLMClient([[_text_chunk(chunk) for chunk in chunks]])
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={"messages": [{"role": "user", "content": "haan"}]},
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert all(not genie.claims_order_placed_or_confirmed(d) for d in deltas)
    assert not genie.claims_order_placed_or_confirmed("".join(deltas))

    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == [genie.NO_PENDING_PREVIEW_NOT_PLACED_REPLY]


def test_false_claim_with_pending_preview_returns_pending_not_placed_reply(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 1)
    _preview_turn(server_url, token, conv_id, monkeypatch)

    fake = StreamingFakeLLMClient(
        [
            [
                _text_chunk("Your order\n"),
                _text_chunk("has been\n"),
                _text_chunk("placed! "),
                _text_chunk("Enjoy."),
            ]
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    resp = httpx.post(
        f"{server_url}/api/chat",
        headers=_auth_headers(token),
        json={
            "conversation_id": conv_id,
            "messages": [
                {"role": "user", "content": "preview my order"},
                {"role": "assistant", "content": "Preview ready."},
                {"role": "user", "content": "maybe later"},
            ],
        },
        timeout=10,
    )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)

    deltas = [e["text"] for e in events if e["type"] == "delta"]
    assert deltas == []
    assistants = [e["text"] for e in events if e["type"] == "assistant"]
    assert assistants == [genie.PENDING_PREVIEW_NOT_PLACED_REPLY]
    assert _order_rows(auth_database, uid) == []


def test_index_html_handles_delta_events_safely() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    assert 'event.type === "delta"' in html
    assert "appendStreamDelta(event.text)" in html
    assert "streamBubble.textContent += text;" in html
    assert "streamBubble.textContent = event.text;" in html
    assert "clearStreamBubble();" in html
    assert 'event.type === "error") {\n        clearStreamBubble();' in html
    assert 'event.type === "done") {\n        clearStreamBubble();' in html
    assert "finally {\n        clearStreamBubble();" in html
