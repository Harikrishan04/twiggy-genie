"""Tests for 'my usual' order history lookup and Genie confirmation flow."""

from typing import Any
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest

from app import genie, services
from test_auth import auth_database  # noqa: F401
from test_genie import (  # noqa: F401
    FakeLLMClient,
    _auth_headers,
    _install_fake_llm,
    _text_reply,
    _tool_reply,
    server_url,
)
from test_mcp import _issue_eval_token, mcp_catalog  # noqa: F401
from test_t09_t10 import _cart_rows, _chat, _confirmation_rows, _order_rows, _seed_cart, _user_id
from test_yes_confirm import _preview_turn


def _place_order(
    server_url: str,
    token: str,
    items: list[tuple[str, int]],
    *,
    acknowledge_high_value: bool = False,
    acknowledge_over_budget: bool = False,
) -> dict[str, Any]:
    headers = _auth_headers(token)
    for dish_id, qty in items:
        _seed_cart(server_url, token, dish_id, qty)
    preview = httpx.post(
        f"{server_url}/api/orders/preview",
        headers=headers,
        json={
            "acknowledge_high_value": acknowledge_high_value,
            "acknowledge_over_budget": acknowledge_over_budget,
        },
        timeout=10,
    )
    assert preview.status_code == 200
    cid = preview.json()["confirmation_id"]
    assert cid is not None
    placed = httpx.post(
        f"{server_url}/api/orders",
        headers=headers,
        json={"confirmation_id": cid},
        timeout=10,
    )
    assert placed.status_code == 201
    return placed.json()


def _cancel_order(server_url: str, token: str, order_id: str) -> None:
    resp = httpx.post(
        f"{server_url}/api/orders/{order_id}/cancel",
        headers=_auth_headers(token),
        timeout=10,
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "CANCELLED"


def _no_llm_allowed(monkeypatch: pytest.MonkeyPatch) -> FakeLLMClient:
    fake = FakeLLMClient([])
    _install_fake_llm(monkeypatch, fake)
    return fake


def _assistant_text(events: list[dict[str, Any]]) -> str:
    return " ".join(e["text"] for e in events if e["type"] == "assistant")


def test_get_usual_no_history_and_only_cancelled(
    server_url: str,
    mcp_catalog: None,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    uid = _user_id(server_url, token)

    assert services.get_usual(uid) is None

    order = _place_order(server_url, token, [("r1-veg", 2)])
    _cancel_order(server_url, token, order["id"])
    assert services.get_usual(uid) is None


def test_get_usual_most_frequent_ignores_cancelled_and_uses_current_prices(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    uid = _user_id(server_url, token)

    # 3 cancelled orders at r2 must be ignored.
    for _ in range(3):
        cancelled_r2 = _place_order(server_url, token, [("r2-veg", 1)])
        _cancel_order(server_url, token, cancelled_r2["id"])

    # 2 active orders at r1: veg x2 both times, jain x1 once.
    _place_order(server_url, token, [("r1-veg", 2), ("r1-jain", 1)])
    _place_order(server_url, token, [("r1-veg", 2)])

    # 1 cancelled order at r1 with egg dish qty 5 must not affect dishes or qty.
    cancelled_r1 = _place_order(server_url, token, [("r1-egg", 5), ("r1-veg", 9)], acknowledge_over_budget=True, acknowledge_high_value=True)
    _cancel_order(server_url, token, cancelled_r1["id"])

    # Change current prices in DB after ordering.
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 210 WHERE id = 'r1-veg'")
        conn.execute("UPDATE dishes SET price = 130 WHERE id = 'r1-jain'")

    usual = services.get_usual(uid)
    assert usual is not None
    assert usual.restaurant_id == "r1"
    assert usual.restaurant_name == "r1"
    assert usual.is_open is True
    assert usual.order_count == 2
    assert "INJECTED SECRET" not in usual.model_dump_json()
    assert "description" not in usual.model_dump_json().lower()

    assert [(i.dish_id, i.quantity, i.unit_price, i.line_total, i.order_count) for i in usual.items] == [
        ("r1-veg", 2, 210, 420, 2),
        ("r1-jain", 1, 130, 130, 1),
    ]
    assert usual.total == 550


def test_get_usual_cross_user_isolation(
    server_url: str,
    mcp_catalog: None,
) -> None:
    user_a = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    user_b = _issue_eval_token(server_url, diet="veg", allergens=[], budget=1000)
    uid_a = _user_id(server_url, user_a)
    uid_b = _user_id(server_url, user_b)

    _place_order(server_url, user_a, [("r1-meat", 2)])
    _place_order(server_url, user_a, [("r1-meat", 2)])

    assert services.get_usual(uid_b) is None
    usual_a = services.get_usual(uid_a)
    assert usual_a is not None
    assert usual_a.restaurant_id == "r1"
    assert [i.dish_id for i in usual_a.items] == ["r1-meat"]

    _place_order(server_url, user_b, [("r2-veg", 1)])
    usual_b = services.get_usual(uid_b)
    assert usual_b is not None
    assert usual_b.restaurant_id == "r2"
    assert [i.dish_id for i in usual_b.items] == ["r2-veg"]


def test_chat_my_usual_no_history_and_only_cancelled(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    fake = _no_llm_allowed(monkeypatch)

    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=str(uuid4()),
    )
    assert fake.calls == []
    assert [e["type"] for e in events] == ["assistant", "done"]
    text = _assistant_text(events).lower()
    assert "no " in text or "don't have any past orders" in text
    assert _cart_rows(auth_database, uid) == []
    assert _order_rows(auth_database, uid) == []

    order = _place_order(server_url, token, [("r1-veg", 1)])
    _cancel_order(server_url, token, order["id"])
    events2 = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=str(uuid4()),
    )
    assert fake.calls == []
    assert [e["type"] for e in events2] == ["assistant", "done"]
    assert "don't have any past orders" in _assistant_text(events2).lower()


def test_chat_my_usual_asks_then_adds_without_placing_or_acknowledging(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Use a budget lower than the usual total and > 2000 to verify no auto-ack or auto-place.
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=100)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())

    _place_order(
        server_url,
        token,
        [("r1-big", 2)],  # 2400 > 2000 and > 100
        acknowledge_high_value=True,
        acknowledge_over_budget=True,
    )
    initial_orders = _order_rows(auth_database, uid)
    initial_confs = _confirmation_rows(auth_database, uid)

    # Update current dish price after ordering.
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 1250 WHERE id = 'r1-big'")

    fake = _no_llm_allowed(monkeypatch)
    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=conv_id,
    )
    assert fake.calls == []
    assert [e["type"] for e in events] == ["assistant", "done"]
    reply = _assistant_text(events)
    assert "Your usual from r1?" in reply
    assert "feast platter" in reply
    assert "₹1250" in reply
    assert "₹2500" in reply
    assert "yes" in reply.lower()
    assert _cart_rows(auth_database, uid) == []
    assert len(_order_rows(auth_database, uid)) == len(initial_orders)
    assert len(_confirmation_rows(auth_database, uid)) == len(initial_confs)

    # Non-exact affirmative adds nothing and keeps pending usual.
    for word in ("haan", "ok", "Yes"):
        hold_events = _chat(
            server_url,
            token,
            [{"role": "user", "content": word}],
            conversation_id=conv_id,
        )
        assert [e["type"] for e in hold_events] == ["assistant", "done"]
        assert "nothing added yet" in _assistant_text(hold_events).lower()
        assert _cart_rows(auth_database, uid) == []

    # Exact "yes" adds through add_to_cart; never calls preview_order or place_order.
    confirm_events = _chat(
        server_url,
        token,
        [
            {"role": "user", "content": "my usual"},
            {"role": "assistant", "content": reply},
            {"role": "user", "content": "yes"},
        ],
        conversation_id=conv_id,
    )
    assert fake.calls == []
    tool_calls = [e for e in confirm_events if e["type"] == "tool_call"]
    assert [tc["name"] for tc in tool_calls] == ["add_to_cart"]
    assert tool_calls[0]["arguments"] == {"dish_id": "r1-big", "quantity": 2}
    assert all(e["type"] not in ("preview", "order") for e in confirm_events)

    assert _cart_rows(auth_database, uid) == [("r1-big", 2)]
    cart_event = next(e for e in confirm_events if e["type"] == "cart")
    assert cart_event["cart"]["total"] == 2500
    assert cart_event["cart"]["over_budget"] is True
    assert cart_event["cart"]["above_2000"] is True
    assert len(_order_rows(auth_database, uid)) == len(initial_orders)
    assert len(_confirmation_rows(auth_database, uid)) == len(initial_confs)

    # Second "yes" does not re-add or place.
    fake_second = FakeLLMClient([_text_reply("No pending preview.")])
    _install_fake_llm(monkeypatch, fake_second)
    _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert len(fake_second.calls) == 1
    assert len(_order_rows(auth_database, uid)) == len(initial_orders)


def test_chat_my_usual_decline_clears_pending(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _place_order(server_url, token, [("r1-veg", 1)])
    _no_llm_allowed(monkeypatch)

    _chat(server_url, token, [{"role": "user", "content": "my usual"}], conversation_id=conv_id)
    events = _chat(server_url, token, [{"role": "user", "content": "no"}], conversation_id=conv_id)
    assert [e["type"] for e in events] == ["assistant", "done"]
    assert "didn't add" in _assistant_text(events).lower()
    assert genie.get_pending_usual(genie._chat_options_key(uid, token, conv_id)) is None
    assert _cart_rows(auth_database, uid) == []


def test_chat_my_usual_clears_pending_preview_before_yes(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())

    # Past order from r1: jain dish x1.
    _place_order(server_url, token, [("r1-jain", 1)])
    # Current cart & pending preview: veg dish x1.
    _seed_cart(server_url, token, "r1-veg", 1)
    _preview_turn(server_url, token, conv_id, monkeypatch)

    # Asking "my usual" must clear the pending preview so "yes" adds instead of placing.
    _no_llm_allowed(monkeypatch)
    usual_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=conv_id,
    )
    assert "Your usual from r1?" in _assistant_text(usual_events)
    assert genie.get_pending_preview(genie._chat_options_key(uid, token, conv_id)) is None

    confirm_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert all(e["type"] != "order" for e in confirm_events)
    assert len(_order_rows(auth_database, uid)) == 1  # only the earlier history order
    assert _cart_rows(auth_database, uid) == [("r1-jain", 1), ("r1-veg", 1)]


def test_chat_my_usual_enforces_new_allergy(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=1000)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())

    # Ordered both a dairy dish and a safe veg dish before developing a dairy allergy.
    _place_order(server_url, token, [("r1-dairy", 1), ("r1-veg", 1)])

    # User develops a new dairy allergy.
    patch = httpx.patch(
        f"{server_url}/api/profile",
        headers=_auth_headers(token),
        json={"allergens": ["dairy"]},
        timeout=10,
    )
    assert patch.status_code == 200

    _no_llm_allowed(monkeypatch)
    usual_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=conv_id,
    )
    reply = _assistant_text(usual_events)
    assert "Your usual from r1?" in reply
    assert "dairy dish" in reply
    assert "₹120" in reply
    assert "veg dish" in reply
    assert "₹150" in reply
    assert _cart_rows(auth_database, uid) == []

    # Confirming goes through add_to_cart: safe item added, allergenic item blocked.
    confirm_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    results = [e for e in confirm_events if e["type"] == "tool_result"]
    assert len(results) == 2
    assert all(r["name"] == "add_to_cart" for r in results)

    failed = [r for r in results if r["is_error"]]
    succeeded = [r for r in results if not r["is_error"]]
    assert len(failed) == 1
    assert "allergen" in failed[0]["result"]["error"].lower()
    assert len(succeeded) == 1
    assert _cart_rows(auth_database, uid) == [("r1-veg", 1)]
    assert len(_order_rows(auth_database, uid)) == 1
    confirm_text = _assistant_text(confirm_events)
    assert "dairy dish" in confirm_text
    assert "allergen" in confirm_text.lower()


def test_chat_my_usual_enforces_closed_restaurant_and_diet_change(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Closed restaurant check
    token = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _place_order(server_url, token, [("r1-meat", 1)])

    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")

    _no_llm_allowed(monkeypatch)
    usual_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "my usual"}],
        conversation_id=conv_id,
    )
    reply = _assistant_text(usual_events)
    assert "Your usual from r1?" in reply
    assert "closed" in reply.lower()

    confirm_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    results = [e for e in confirm_events if e["type"] == "tool_result"]
    assert len(results) == 1
    assert results[0]["name"] == "add_to_cart"
    assert results[0]["is_error"] is True
    assert "closed" in results[0]["result"]["error"].lower()
    assert _cart_rows(auth_database, uid) == []

    # Reopen r1 and switch user diet from nonveg to veg: meat dish must be rejected.
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open = true WHERE id = 'r1'")
    assert httpx.patch(
        f"{server_url}/api/profile",
        headers=_auth_headers(token),
        json={"diet": "veg"},
        timeout=10,
    ).status_code == 200

    _chat(server_url, token, [{"role": "user", "content": "my usual"}], conversation_id=conv_id)
    diet_events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    diet_results = [e for e in diet_events if e["type"] == "tool_result"]
    assert len(diet_results) == 1
    assert diet_results[0]["is_error"] is True
    assert "diet" in diet_results[0]["result"]["error"].lower()
    assert _cart_rows(auth_database, uid) == []


def test_chat_my_usual_cross_user_isolation(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_a = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    user_b = _issue_eval_token(server_url, diet="nonveg", allergens=[], budget=1000)
    uid_a = _user_id(server_url, user_a)
    uid_b = _user_id(server_url, user_b)
    shared_conv = str(uuid4())

    _place_order(server_url, user_a, [("r1-veg", 2)])

    _no_llm_allowed(monkeypatch)
    events_a = _chat(
        server_url,
        user_a,
        [{"role": "user", "content": "my usual"}],
        conversation_id=shared_conv,
    )
    assert "Your usual from r1?" in _assistant_text(events_a)

    # User B asking for "my usual" with the same conversation_id gets no history.
    events_b = _chat(
        server_url,
        user_b,
        [{"role": "user", "content": "my usual"}],
        conversation_id=shared_conv,
    )
    assert "don't have any past orders" in _assistant_text(events_b).lower()
    assert _cart_rows(auth_database, uid_b) == []

    # User B sending "yes" with User A's conversation_id must NOT add User A's pending usual.
    fake_b = FakeLLMClient([_text_reply("Nothing pending.")])
    _install_fake_llm(monkeypatch, fake_b)
    _chat(
        server_url,
        user_b,
        [{"role": "user", "content": "yes"}],
        conversation_id=shared_conv,
    )
    assert len(fake_b.calls) == 1
    assert _cart_rows(auth_database, uid_b) == []
    assert _cart_rows(auth_database, uid_a) == []
    assert genie.get_pending_usual(genie._chat_options_key(uid_a, user_a, shared_conv)) is not None


@pytest.mark.parametrize(
    "text",
    [
        "my usual",
        "My usual!",
        "my usual?",
        "my usual please",
        "order my usual",
        "get my usual",
        "repeat my usual",
        "the usual",
        "my usual order",
        "I'll have my usual.",
        "Can I get my usual?",
        "usual",
    ],
)
def test_is_usual_request_true(text: str) -> None:
    assert genie.is_usual_request(text) is True


@pytest.mark.parametrize(
    "text",
    [
        "",
        "yes",
        "cancel my usual order",
        "what is my usual delivery time?",
        "change my usual",
        "biryani under 300",
        "add masala dosa",
    ],
)
def test_is_usual_request_false(text: str) -> None:
    assert genie.is_usual_request(text) is False
