"""Tests preventing false order confirmations in Genie."""

from uuid import uuid4

import pytest

from app import genie
from test_auth import auth_database  # noqa: F401
from test_genie import (  # noqa: F401
    FakeLLMClient,
    _install_fake_llm,
    _text_reply,
    _tool_reply,
    server_url,
)
from test_mcp import _issue_eval_token, mcp_catalog  # noqa: F401
from test_t09_t10 import _cart_rows, _chat, _order_rows, _seed_cart, _user_id
from test_yes_confirm import _preview_turn


@pytest.mark.parametrize(
    "reply",
    [
        "haan",
        "ha",
        "ok",
        "confirm",
        "sure",
        "go ahead",
        "Haan!",
        "OK",
        "okay",
        "proceed",
        "haan ji",
        "theek hai",
        "kar do",
    ],
)
def test_pending_preview_non_exact_affirmative_skips_llm_and_keeps_preview(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)
    _preview_turn(server_url, token, conv_id, monkeypatch)

    fake = FakeLLMClient([_text_reply("Your order is confirmed!")])
    _install_fake_llm(monkeypatch, fake)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": reply}],
        conversation_id=conv_id,
    )

    assert fake.calls == []
    assert [e["type"] for e in events] == ["assistant", "done"]
    assert events[0]["text"] == "Your order is NOT placed yet. Type yes or click Confirm."
    assert "confirmed" not in events[0]["text"].lower()
    assert events[1] == {"type": "done", "steps": 0, "limit_reached": False}
    assert _order_rows(auth_database, uid) == []
    assert _cart_rows(auth_database, uid) == [("r1-veg", 2)]
    assert genie.get_pending_preview(genie._chat_options_key(uid, token, conv_id)) is not None

    # Exact "yes" still places the order because the preview stayed pending.
    fake_none = FakeLLMClient([])
    _install_fake_llm(monkeypatch, fake_none)
    confirm_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert fake_none.calls == []
    assert confirm_events[0]["type"] == "order"
    assert len(_order_rows(auth_database, uid)) == 1


def test_haan_with_false_confirm_llm_without_pending_preview(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 1)

    fake = FakeLLMClient([_text_reply("Your order is confirmed! It will arrive soon.")])
    _install_fake_llm(monkeypatch, fake)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "haan"}],
        conversation_id=conv_id,
    )

    assistant_text = " ".join(e["text"] for e in events if e["type"] == "assistant")
    assert "not placed yet" in assistant_text.lower()
    assert "confirmed" not in assistant_text.lower()
    assert _order_rows(auth_database, uid) == []
    assert _cart_rows(auth_database, uid) == [("r1-veg", 1)]


def test_haan_with_false_confirm_llm_on_over_budget_preview(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=200)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)
    preview_events = _preview_turn(server_url, token, conv_id, monkeypatch)
    preview_event = next(e for e in preview_events if e["type"] == "preview")
    assert preview_event["preview"]["confirmation_id"] is None

    fake = FakeLLMClient([_text_reply("Your order is confirmed!")])
    _install_fake_llm(monkeypatch, fake)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "haan"}],
        conversation_id=conv_id,
    )

    assistant_text = " ".join(e["text"] for e in events if e["type"] == "assistant")
    assert "not placed yet" in assistant_text.lower()
    assert "confirmed" not in assistant_text.lower()
    assert _order_rows(auth_database, uid) == []
    assert _cart_rows(auth_database, uid) == [("r1-veg", 2)]


def test_preview_turn_reply_written_by_python_not_model(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)

    fake = FakeLLMClient(
        [
            _tool_reply(("p1", "preview_order", {}), content="Your order is confirmed!"),
            _text_reply("Your order has been placed and confirmed!"),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "preview my order"}],
        conversation_id=conv_id,
    )

    preview_event = next(e for e in events if e["type"] == "preview")
    preview = preview_event["preview"]
    assistant_events = [e for e in events if e["type"] == "assistant"]
    assert len(assistant_events) == 1
    reply = assistant_events[0]["text"]

    item = preview["items"][0]
    assert f"{item['quantity']}x {item['name']}" in reply
    assert f"₹{preview['total']}" in reply
    assert str(preview["eta_minutes"]) in reply
    assert "not placed yet" in reply.lower()
    assert "type yes or click confirm" in reply.lower()
    assert "confirmed" not in reply.lower()
    assert preview["confirmation_id"] not in reply
    assert _order_rows(auth_database, uid) == []


def test_preview_turn_over_budget_reply_written_by_python(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=200)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)

    fake = FakeLLMClient(
        [
            _tool_reply(("p1", "preview_order", {})),
            _text_reply("Order placed! Enjoy your food."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "preview my order"}],
        conversation_id=conv_id,
    )

    preview = next(e for e in events if e["type"] == "preview")["preview"]
    reply = next(e["text"] for e in events if e["type"] == "assistant")
    assert f"₹{preview['total']}" in reply
    assert str(preview["eta_minutes"]) in reply
    assert "over your budget" in reply.lower()
    assert "not placed yet" in reply.lower()
    assert "acknowledge" in reply.lower()
    assert "placed!" not in reply.lower()
    assert _order_rows(auth_database, uid) == []


@pytest.mark.parametrize(
    "text",
    [
        "haan",
        "ha",
        "ok",
        "okay",
        "confirm",
        "sure",
        "go ahead",
        "Yes",
        "YES",
        "yes!",
        "yes please",
        " yes",
        "yes ",
        "haan ji",
        "ok, confirm!",
        "👍",
    ],
)
def test_is_non_exact_affirmative_true(text: str) -> None:
    assert genie.is_non_exact_affirmative(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "yes",
        "",
        "   ",
        "no",
        "cancel",
        "wait",
        "add another dosa",
        "make it two",
        "ok add coke",
        "yes, remove one",
        "what is the ETA?",
    ],
)
def test_is_non_exact_affirmative_false(text: str) -> None:
    assert genie.is_non_exact_affirmative(text) is False


@pytest.mark.parametrize(
    "text",
    [
        "Your order is confirmed!",
        "Your order has been placed.",
        "Order confirmed! Enjoy your meal.",
        "Order placed successfully.",
        "I've placed your order for 2 dosas.",
        "I have confirmed your order.",
        "Order #123 is confirmed.",
        "Confirmed! Your food will arrive soon.",
        "Thanks for your order!",
        "Your order will arrive in 25 minutes.",
        "Order confirmation: ABC123",
        "Haan, order confirmed!",
        "Order confirm ho gaya.",
        "I just booked your order.",
        "It's confirmed!",
        "I've placed it!",
    ],
)
def test_claims_order_placed_or_confirmed_blocks_false_claims(text: str) -> None:
    assert genie.claims_order_placed_or_confirmed(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "Your order is NOT placed yet. Type yes or click Confirm.",
        "Your order has not been confirmed yet.",
        "No order was placed.",
        "I haven't placed your order yet.",
        "I cannot confirm your order without your click.",
        "Preview ready. Please click Confirm or type yes to place it.",
        "I've added 2x Masala Dosa to your cart.",
        "Your cart total is ₹300.",
        "Your order is currently PREPARING.",
    ],
)
def test_claims_order_placed_or_confirmed_allows_safe_text(text: str) -> None:
    assert genie.claims_order_placed_or_confirmed(text) is False
