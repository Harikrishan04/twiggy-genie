"""Tests for GET /api/orders/{order_id}/events SSE endpoint and frontend tracking."""

import asyncio
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import UUID, uuid4

import jwt
import pytest
from fastapi.testclient import TestClient

from app import main, services
from test_auth import TEST_SECRET, auth_database, bearer, client  # noqa: F401
from test_orders import _add, _auth, _backdate_order, _place, _preview, order_catalog  # noqa: F401

INDEX_HTML = Path(__file__).resolve().parent.parent / "app" / "static" / "index.html"


def _parse_sse_events(body: str) -> list[dict]:
    events = []
    for frame in body.split("\n\n"):
        for line in frame.split("\n"):
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def _place_test_order(client: TestClient, headers: dict[str, str], dish_id: str = "r1-veg") -> dict:
    _add(client, headers, dish_id, 1)
    preview = _preview(client, headers)
    assert preview.status_code == 200
    cid = preview.json()["confirmation_id"]
    placed = _place(client, headers, cid)
    assert placed.status_code == 201
    return placed.json()


def _extract_js_block(script: str, start_marker: str) -> str:
    start = script.index(start_marker)
    brace_start = script.index("{", start)
    depth = 0
    i = brace_start
    while i < len(script):
        ch = script[i]
        if ch in ('"', "'", "`"):
            quote = ch
            i += 1
            while i < len(script):
                if script[i] == "\\":
                    i += 2
                    continue
                if script[i] == quote:
                    break
                i += 1
        elif ch == "/" and i + 1 < len(script) and script[i + 1] == "/":
            nl = script.find("\n", i + 2)
            if nl == -1:
                break
            i = nl
        elif ch == "/" and i + 1 < len(script) and script[i + 1] == "*":
            end = script.find("*/", i + 2)
            if end == -1:
                raise AssertionError("Unterminated block comment")
            i = end + 1
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return script[start : i + 1]
        i += 1
    raise AssertionError(f"Unbalanced braces for {start_marker}")


def test_order_events_require_bearer_header_never_url_token(
    client: TestClient, order_catalog: None,
) -> None:
    owner_headers = _auth(client)
    order = _place_test_order(client, owner_headers)
    token = owner_headers["Authorization"].split(" ", 1)[1]
    url = f"/api/orders/{order['id']}/events"

    expired = jwt.encode(
        {
            "sub": str(uuid4()),
            "iat": datetime.now(timezone.utc) - timedelta(hours=25),
            "exp": datetime.now(timezone.utc) - timedelta(hours=1),
        },
        TEST_SECRET,
        algorithm="HS256",
    )

    # Missing, malformed, invalid, and expired Authorization headers all return 401.
    for headers in (
        {},
        {"Authorization": "Basic abc"},
        {"Authorization": "Bearer not-a-jwt"},
        bearer(expired),
    ):
        resp = client.get(url, headers=headers)
        assert resp.status_code == 401
        assert resp.headers.get("www-authenticate") == "Bearer"

    # Passing a valid token in the query string without a bearer header must be rejected.
    resp = client.get(f"{url}?token={token}")
    assert resp.status_code == 401
    assert resp.headers.get("www-authenticate") == "Bearer"

    # Invalid order id UUID fails validation.
    assert client.get("/api/orders/not-a-uuid/events", headers=owner_headers).status_code == 422


def test_order_events_enforces_ownership(
    client: TestClient, order_catalog: None,
) -> None:
    owner = _auth(client)
    other = _auth(client)
    order = _place_test_order(client, owner)

    # Another user cannot read the owner's event stream.
    denied = client.get(f"/api/orders/{order['id']}/events", headers=other)
    assert denied.status_code == 404

    # Non-existent order also returns 404.
    missing = client.get(f"/api/orders/{uuid4()}/events", headers=owner)
    assert missing.status_code == 404

    # Owner's order remains intact.
    assert client.get(f"/api/orders/{order['id']}", headers=owner).json()["status"] == "PLACED"


def test_order_events_streams_changes_only_and_stops_at_delivered(
    client: TestClient,
    order_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert main.ORDER_EVENTS_POLL_SECONDS == 5.0

    owner = _auth(client)
    order = _place_test_order(client, owner)
    order_id = order["id"]

    # Backdate the order on consecutive polls, including duplicate elapsed times.
    elapsed_schedule = [0, 0, 35, 35, 95, 185, 185, 305]
    call_count = 0
    sleep_args: list[float] = []
    real_track = services.track_order
    real_sleep = asyncio.sleep

    def fake_track(user_id: UUID, oid: UUID) -> services.Order:
        nonlocal call_count
        idx = call_count
        call_count += 1
        if idx < len(elapsed_schedule):
            _backdate_order(auth_database, str(oid), elapsed_schedule[idx])
        return real_track(user_id, oid)

    async def fake_sleep(seconds: float) -> None:
        sleep_args.append(seconds)
        await real_sleep(0)

    monkeypatch.setattr(services, "track_order", fake_track)
    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    with client.stream("GET", f"/api/orders/{order_id}/events", headers=owner) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"
        body = resp.read().decode("utf-8")

    events = _parse_sse_events(body)
    assert [e["status"] for e in events] == [
        "PLACED",
        "ACCEPTED",
        "PREPARING",
        "OUT_FOR_DELIVERY",
        "DELIVERED",
    ]
    assert all(e["order_id"] == order_id for e in events)
    assert all("confirmation_id" not in e and "token" not in e for e in events)
    assert call_count == len(elapsed_schedule)
    assert sleep_args == [5.0] * (len(elapsed_schedule) - 1)


def test_order_events_stops_at_cancelled(
    client: TestClient,
    order_catalog: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _auth(client)
    order = _place_test_order(client, owner)
    order_id = order["id"]

    real_track = services.track_order
    real_sleep = asyncio.sleep
    calls = 0

    def fake_track(user_id: UUID, oid: UUID) -> services.Order:
        nonlocal calls
        calls += 1
        if calls == 3:
            services.cancel_order(user_id, oid)
        return real_track(user_id, oid)

    async def fake_sleep(seconds: float) -> None:
        await real_sleep(0)

    monkeypatch.setattr(services, "track_order", fake_track)
    monkeypatch.setattr(main.asyncio, "sleep", fake_sleep)

    with client.stream("GET", f"/api/orders/{order_id}/events", headers=owner) as resp:
        assert resp.status_code == 200
        body = resp.read().decode("utf-8")

    events = _parse_sse_events(body)
    assert [e["status"] for e in events] == ["PLACED", "CANCELLED"]
    assert calls == 3


def test_order_events_already_terminal_emits_once_without_sleeping(
    client: TestClient,
    order_catalog: None,
    auth_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner = _auth(client)
    delivered_order = _place_test_order(client, owner)
    _backdate_order(auth_database, delivered_order["id"], 305)

    cancelled_order = _place_test_order(client, owner)
    assert client.post(f"/api/orders/{cancelled_order['id']}/cancel", headers=owner).status_code == 200

    slept = False

    async def fail_sleep(seconds: float) -> None:
        nonlocal slept
        slept = True
        raise AssertionError("Should not sleep for terminal orders")

    monkeypatch.setattr(main.asyncio, "sleep", fail_sleep)

    for order_id, expected_status in (
        (delivered_order["id"], "DELIVERED"),
        (cancelled_order["id"], "CANCELLED"),
    ):
        with client.stream("GET", f"/api/orders/{order_id}/events", headers=owner) as resp:
            assert resp.status_code == 200
            events = _parse_sse_events(resp.read().decode("utf-8"))
        assert [e["status"] for e in events] == [expected_status]
    assert not slept


def test_frontend_tracks_order_events_with_fetch_no_llm_and_stops_on_logout() -> None:
    html = INDEX_HTML.read_text(encoding="utf-8")
    match = re.search(r"<script>([\s\S]*)</script>", html)
    assert match is not None
    script = match.group(1)

    # Never use EventSource or put a token in a URL.
    assert "EventSource" not in html
    assert "?token" not in html

    track_fn = _extract_js_block(script, "async function trackOrderStatus(order, statusLineEl = null)")
    assert "fetch(`/api/orders/${encodeURIComponent(orderId)}/events`" in track_fn
    assert "headers: authHeaders()" in track_fn
    assert "signal: controller.signal" in track_fn
    assert "TERMINAL_ORDER_STATUSES.has(status)" in track_fn
    assert "TERMINAL_ORDER_STATUSES.has(order.status)" in track_fn
    assert 'addMessage("assistant", formatOrderStatusMessage(orderId, status));' in track_fn
    # Must never trigger an LLM call or mutate chatHistory.
    assert "sendChat(" not in track_fn
    assert "/api/chat" not in track_fn
    assert "chatHistory" not in track_fn

    # Started for every placed order rendered in chat (Confirm button and chat "yes").
    render_fn = _extract_js_block(script, "function renderOrderCard(order, fallbackEtaMinutes)")
    assert "trackOrderStatus(order, statusLine);" in render_fn

    # Aborted on logout / session clear.
    clear_fn = _extract_js_block(script, 'function clearSession(message = "")')
    assert "stopOrderEventStreams();" in clear_fn
    stop_fn = _extract_js_block(script, "function stopOrderEventStreams()")
    assert "controller.abort();" in stop_fn
    assert "orderEventControllers.clear();" in stop_fn

    # Still no unsafe HTML sinks.
    for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
        assert sink not in html
