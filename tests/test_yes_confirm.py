"""Tests for exact 'yes' confirmation of a pending Genie preview."""

from typing import Any
from uuid import UUID, uuid4

import httpx
import psycopg
import pytest

from app import genie
from test_auth import auth_database  # noqa: F401
from test_genie import (  # noqa: F401
    FakeLLMClient,
    _auth_headers,
    _install_fake_llm,
    _parse_sse,
    _text_reply,
    _tool_reply,
    server_url,
)
from test_mcp import _issue_eval_token, mcp_catalog  # noqa: F401
from test_t09_t10 import _cart_rows, _chat, _confirmation_rows, _order_rows, _seed_cart, _user_id


def _preview_turn(
    server_url: str,
    token: str,
    conv_id: str,
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, Any]]:
    fake = FakeLLMClient(
        [
            _tool_reply(("p1", "preview_order", {})),
            _text_reply("Preview ready. Click Confirm or type yes."),
        ]
    )
    _install_fake_llm(monkeypatch, fake)
    return _chat(
        server_url,
        token,
        [{"role": "user", "content": "preview my order"}],
        conversation_id=conv_id,
    )


def _no_llm_allowed(monkeypatch: pytest.MonkeyPatch) -> FakeLLMClient:
    """Install a FakeLLMClient with zero replies so any LLM call fails the test."""
    fake = FakeLLMClient([])
    _install_fake_llm(monkeypatch, fake)
    return fake


def test_exact_yes_places_order_without_llm(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 2)

    preview_events = _preview_turn(server_url, token, conv_id, monkeypatch)
    preview_event = next(e for e in preview_events if e["type"] == "preview")
    confirmation_id = preview_event["preview"]["confirmation_id"]
    assert confirmation_id is not None
    assert _order_rows(auth_database, uid) == []

    # Remove LLM env config too: exact "yes" must not even load LLM config.
    fake_none = _no_llm_allowed(monkeypatch)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)

    events = _chat(
        server_url,
        token,
        [
            {"role": "user", "content": "preview my order"},
            {"role": "assistant", "content": "Preview ready. Click Confirm or type yes."},
            {"role": "user", "content": "yes"},
        ],
        conversation_id=conv_id,
    )
    assert fake_none.calls == []
    event_types = [e["type"] for e in events]
    assert event_types == ["order", "assistant", "cart", "done"]
    assert "confirmation_id" not in events[0]["order"]
    assert confirmation_id not in str(events[0]["order"])
    assert events[0]["order"]["status"] == "PLACED"
    assert events[0]["order"]["total"] == 300
    assert events[-1] == {"type": "done", "steps": 0, "limit_reached": False}

    orders = _order_rows(auth_database, uid)
    assert len(orders) == 1
    assert orders[0][1] == "r1"
    assert orders[0][2] == 300
    assert orders[0][3] == "PLACED"
    assert _cart_rows(auth_database, uid) == []
    confs = _confirmation_rows(auth_database, uid)
    assert len(confs) == 1
    assert confs[0][3] is True

    # A second "yes" does not place another order (preview was popped).
    fake_second = FakeLLMClient([_text_reply("There is no pending preview.")])
    _install_fake_llm(monkeypatch, fake_second)
    _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert len(fake_second.calls) == 1
    assert len(_order_rows(auth_database, uid)) == 1


@pytest.mark.parametrize("reply", ["Yes", "YES", "yes!", "yes please", " yes", "yes "])
def test_non_exact_yes_does_not_place_order(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    reply: str,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 1)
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
    assert events[1] == {"type": "done", "steps": 0, "limit_reached": False}
    assert _order_rows(auth_database, uid) == []
    assert _cart_rows(auth_database, uid) == [("r1-veg", 1)]
    assert genie.get_pending_preview(genie._chat_options_key(uid, token, conv_id)) is not None


@pytest.mark.parametrize(
    "budget,dish_id,qty",
    [
        (200, "r1-veg", 2),    # over budget (300 > 200)
        (5000, "r1-big", 2),   # above 2000 (2400 > 2000)
        (500, "r1-big", 2),    # both over budget and above 2000
    ],
)
def test_exact_yes_never_sets_acknowledgements(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    budget: int,
    dish_id: str,
    qty: int,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=budget)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, dish_id, qty)

    preview_events = _preview_turn(server_url, token, conv_id, monkeypatch)
    preview_event = next(e for e in preview_events if e["type"] == "preview")
    assert preview_event["preview"]["confirmation_id"] is None
    assert _confirmation_rows(auth_database, uid) == []

    fake = FakeLLMClient([_text_reply("Please acknowledge the warning in the UI first.")])
    _install_fake_llm(monkeypatch, fake)
    _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert len(fake.calls) == 1
    assert _confirmation_rows(auth_database, uid) == []
    assert _order_rows(auth_database, uid) == []
    assert _cart_rows(auth_database, uid) == [(dish_id, qty)]


@pytest.mark.parametrize(
    "staleness,expected_status,expected_phrase",
    [
        ("cart_changed", 409, "changed"),
        ("restaurant_closed", 409, "closed"),
        ("expired", 409, "expired"),
        ("already_used", 409, "already used"),
        ("budget_changed", 409, "changed"),
    ],
)
def test_stale_preview_fails_on_exact_yes_without_llm(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
    staleness: str,
    expected_status: int,
    expected_phrase: str,
) -> None:
    token = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid = _user_id(server_url, token)
    conv_id = str(uuid4())
    _seed_cart(server_url, token, "r1-veg", 1)

    preview_events = _preview_turn(server_url, token, conv_id, monkeypatch)
    confirmation_id = next(e for e in preview_events if e["type"] == "preview")["preview"]["confirmation_id"]
    assert confirmation_id is not None

    expected_orders = 0
    if staleness == "cart_changed":
        _seed_cart(server_url, token, "r1-veg", 2)
    elif staleness == "restaurant_closed":
        with psycopg.connect(auth_database) as conn:
            conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")
    elif staleness == "expired":
        with psycopg.connect(auth_database) as conn:
            conn.execute(
                "UPDATE order_confirmations SET expires_at = now() - interval '1 minute' WHERE id = %s",
                (UUID(confirmation_id),),
            )
    elif staleness == "already_used":
        resp = httpx.post(
            f"{server_url}/api/chat/confirm",
            headers=_auth_headers(token),
            json={"confirmation_id": confirmation_id},
            timeout=10,
        )
        assert resp.status_code == 201
        expected_orders = 1
    elif staleness == "budget_changed":
        resp = httpx.patch(
            f"{server_url}/api/profile",
            headers=_auth_headers(token),
            json={"default_budget": 100},
            timeout=10,
        )
        assert resp.status_code == 200

    fake_none = _no_llm_allowed(monkeypatch)
    events = _chat(
        server_url,
        token,
        [{"role": "user", "content": "yes"}],
        conversation_id=conv_id,
    )
    assert fake_none.calls == []
    assert len(events) == 1
    assert events[0]["type"] == "error"
    assert events[0]["status"] == expected_status
    assert expected_phrase in events[0]["detail"].lower()
    assert len(_order_rows(auth_database, uid)) == expected_orders


def test_pending_preview_is_isolated_by_user_and_conversation(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    token_a = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    token_b = _issue_eval_token(server_url, diet="veg", allergens=[], budget=500)
    uid_a = _user_id(server_url, token_a)
    uid_b = _user_id(server_url, token_b)
    conv_1 = str(uuid4())
    conv_2 = str(uuid4())
    _seed_cart(server_url, token_a, "r1-veg", 1)
    _preview_turn(server_url, token_a, conv_1, monkeypatch)

    # Same user, different conversation_id must not confirm conv_1's preview.
    fake_other_conv = FakeLLMClient([_text_reply("No preview here.")])
    _install_fake_llm(monkeypatch, fake_other_conv)
    _chat(server_url, token_a, [{"role": "user", "content": "yes"}], conversation_id=conv_2)
    assert len(fake_other_conv.calls) == 1
    assert _order_rows(auth_database, uid_a) == []

    # Different user, same conversation_id must not confirm user A's preview.
    fake_other_user = FakeLLMClient([_text_reply("No preview here.")])
    _install_fake_llm(monkeypatch, fake_other_user)
    _chat(server_url, token_b, [{"role": "user", "content": "yes"}], conversation_id=conv_1)
    assert len(fake_other_user.calls) == 1
    assert _order_rows(auth_database, uid_a) == []
    assert _order_rows(auth_database, uid_b) == []

    # Original user + original conversation still succeeds without LLM.
    fake_none = _no_llm_allowed(monkeypatch)
    events = _chat(server_url, token_a, [{"role": "user", "content": "yes"}], conversation_id=conv_1)
    assert fake_none.calls == []
    assert events[0]["type"] == "order"
    assert len(_order_rows(auth_database, uid_a)) == 1
    assert genie.get_pending_preview(genie._chat_options_key(uid_a, token_a, conv_1)) is None
