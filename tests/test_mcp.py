"""End-to-end tests for the /mcp Streamable HTTP endpoint using the real mcp==2.4.1 client."""

import asyncio
import json
import re
import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import jwt
import psycopg
import pytest
import uvicorn
from mcp import Client
from mcp.client.oauth import AuthorizationRequiredError, BearerAuth, OAuthError

from app.main import app
from scripts.seed import main as seed
from test_auth import TEST_SECRET, auth_database  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_TOOLS = {
    "search_restaurants",
    "get_menu",
    "add_to_cart",
    "view_cart",
    "preview_order",
    "place_order",
    "track_order",
    "cancel_order",
}
INJECTED_RESTAURANT_IDS = ("R007", "R023", "R041", "R058", "R077", "R096", "R111", "R118")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@contextmanager
def run_server() -> Iterator[str]:
    port = _free_port()
    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive():
                raise RuntimeError("uvicorn server exited before starting")
            if time.monotonic() > deadline:
                raise TimeoutError("uvicorn server did not start in time")
            time.sleep(0.02)
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture
def server_url(auth_database: str) -> Iterator[str]:
    with run_server() as url:
        yield url


@pytest.fixture
def mcp_catalog(auth_database: str) -> None:
    with psycopg.connect(auth_database) as conn:
        for rid, city, opened, lat in [
            ("r1", "Mumbai", True, 19.076),
            ("r2", "Mumbai", True, 19.076),
            ("closed", "Mumbai", False, 19.076),
            ("delhi1", "Delhi", True, 28.6139),
        ]:
            conn.execute(
                "INSERT INTO restaurants VALUES (%s,%s,%s,'Indian',%s,%s,72.8777,4.5,'all day',%s,2)",
                (rid, rid, city, "INJECTED SECRET DESCRIPTION", lat, opened),
            )
        dishes = [
            ("r1-veg", "r1", "veg dish", "veg", False, [], 150, 15),
            ("r1-jain", "r1", "jain dish", "veg", True, [], 100, 10),
            ("r1-egg", "r1", "egg dish", "egg", False, [], 200, 20),
            ("r1-meat", "r1", "meat dish", "nonveg", False, [], 300, 25),
            ("r1-dairy", "r1", "dairy dish", "veg", True, ["dairy"], 120, 12),
            ("r1-big", "r1", "feast platter", "veg", True, [], 1200, 20),
            ("r2-veg", "r2", "other veg dish", "veg", True, [], 180, 15),
            ("closed-veg", "closed", "closed veg dish", "veg", True, [], 100, 10),
            ("delhi1-veg", "delhi1", "delhi veg dish", "veg", True, [], 140, 15),
            ("delhi1-meat", "delhi1", "delhi meat dish", "nonveg", False, [], 280, 20),
        ]
        for did, rid, name, veg_type, jain, allergens, price, prep in dishes:
            conn.execute(
                "INSERT INTO dishes VALUES (%s,%s,%s,%s,%s,1,%s,%s,%s,4.5)",
                (did, rid, name, veg_type, jain, allergens, price, prep),
            )


def _issue_eval_token(base_url: str, **overrides: object) -> str:
    payload = {"city": "Mumbai", "diet": "nonveg", "allergens": [], "budget": 500} | overrides
    response = httpx.post(f"{base_url}/api/eval/token", json=payload, timeout=10)
    assert response.status_code == 200
    return response.json()["token"]


def _profile(base_url: str, token: str) -> dict:
    response = httpx.get(
        f"{base_url}/api/profile",
        headers={"Authorization": f"Bearer {token}"},
        timeout=10,
    )
    assert response.status_code == 200
    return response.json()


def _error_text(result) -> str:
    text = "\n".join(getattr(block, "text", "") for block in result.content)
    assert result.is_error is True
    assert "Traceback" not in text
    assert 'File "' not in text
    return text


def _result_json(result) -> dict:
    assert result.is_error is False
    assert isinstance(result.structured_content, dict)
    return result.structured_content


def test_list_tools_and_schemas(server_url: str, mcp_catalog: None) -> None:
    token = _issue_eval_token(server_url)

    async def run() -> None:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(token)) as client:
            listed = await client.list_tools()
            by_name = {tool.name: tool for tool in listed.tools}
            assert set(by_name) == EXPECTED_TOOLS
            for name, tool in by_name.items():
                assert tool.description, f"{name} missing description"
                assert tool.input_schema.get("type") == "object"
                assert "user_id" not in tool.input_schema.get("properties", {})
                assert tool.output_schema is not None
                assert tool.output_schema.get("type") == "object"

            add_desc = by_name["add_to_cart"].description.lower()
            assert "set" in add_desc
            assert "0" in add_desc and "remove" in add_desc

            preview_desc = by_name["preview_order"].description.lower()
            assert "2000" in preview_desc
            assert "acknowledge_high_value" in preview_desc
            assert "default_budget" in preview_desc
            assert "acknowledge_over_budget" in preview_desc
            preview_props = by_name["preview_order"].input_schema.get("properties", {})
            assert "acknowledge_high_value" in preview_props
            assert "acknowledge_over_budget" in preview_props

            search_props = by_name["search_restaurants"].input_schema.get("properties", {})
            assert "restaurant_name" in search_props
            assert "dish_name" in search_props

    asyncio.run(run())


def test_missing_invalid_and_expired_tokens_return_401(
    server_url: str, mcp_catalog: None,
) -> None:
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }
    valid_token = _issue_eval_token(server_url)
    user_id = _profile(server_url, valid_token)["id"]
    now = datetime.now(timezone.utc)
    expired = jwt.encode(
        {"sub": user_id, "iat": now - timedelta(hours=2), "exp": now - timedelta(hours=1)},
        TEST_SECRET,
        algorithm="HS256",
    )
    wrong_secret = jwt.encode(
        {"sub": user_id, "iat": now, "exp": now + timedelta(hours=1)},
        "wrong-secret-at-least-32-bytes-long!!",
        algorithm="HS256",
    )

    bad_headers = [
        {},
        {"Authorization": "Bearer not-a-token"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
        {"Authorization": f"Bearer {expired}"},
        {"Authorization": f"Bearer {wrong_secret}"},
    ]
    for headers in bad_headers:
        post_resp = httpx.post(f"{server_url}/mcp", json=init_body, headers=headers, timeout=10)
        assert post_resp.status_code == 401
        assert "Bearer" in post_resp.headers.get("www-authenticate", "")
        get_resp = httpx.get(f"{server_url}/mcp", headers=headers, timeout=10)
        assert get_resp.status_code == 401

    async def client_rejected() -> None:
        with pytest.raises((AuthorizationRequiredError, OAuthError)):
            async with Client(f"{server_url}/mcp", auth=BearerAuth("invalid-token")) as client:
                await client.list_tools()

    asyncio.run(client_rejected())


def test_allowed_hosts_configurable(
    auth_database: str, mcp_catalog: None, monkeypatch: pytest.MonkeyPatch,
) -> None:
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }
    with run_server() as base_url:
        token = _issue_eval_token(base_url)
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
            "Host": "evil.example.com",
        }
        blocked = httpx.post(f"{base_url}/mcp", json=init_body, headers=headers, timeout=10)
        assert blocked.status_code == 421

    monkeypatch.setenv("MCP_ALLOWED_HOSTS", "127.0.0.1:*,deployed.example.com")
    with run_server() as base_url:
        token = _issue_eval_token(base_url)
        allowed_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/json, text/event-stream",
            "Host": "deployed.example.com",
        }
        allowed = httpx.post(f"{base_url}/mcp", json=init_body, headers=allowed_headers, timeout=10)
        assert allowed.status_code == 200

        blocked_headers = allowed_headers | {"Host": "evil.example.com"}
        blocked = httpx.post(f"{base_url}/mcp", json=init_body, headers=blocked_headers, timeout=10)
        assert blocked.status_code == 421


def test_full_order_flow_high_value_and_errors(
    server_url: str, mcp_catalog: None, auth_database: str,
) -> None:
    token = _issue_eval_token(server_url, diet="nonveg", allergens=["dairy"], budget=500)

    async def run() -> None:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(token)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {"cuisine": "Indian"}))
            ids = {r["id"] for r in found["restaurants"]}
            assert ids == {"r1", "r2"}
            assert "description" not in json.dumps(found).lower()

            menu = _result_json(await client.call_tool("get_menu", {"restaurant_id": "r1"}))
            assert "r1-dairy" not in {d["id"] for d in menu["dishes"]}
            assert "description" not in json.dumps(menu).lower()

            # add_to_cart SETS quantity (not adds) and 0 removes.
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 2}))
            assert cart["total"] == 300
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 1}))
            assert cart["total"] == 150
            assert cart["items"][0]["quantity"] == 1
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 0}))
            assert cart["items"] == []
            assert cart["total"] == 0

            # Guardrails return readable tool errors without tracebacks.
            assert "allergen" in _error_text(
                await client.call_tool("add_to_cart", {"dish_id": "r1-dairy", "quantity": 1})
            ).lower()
            assert "closed" in _error_text(
                await client.call_tool("add_to_cart", {"dish_id": "closed-veg", "quantity": 1})
            ).lower()
            assert _error_text(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": -1}))
            assert _error_text(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 51}))

            # Over both default_budget (500) and high-value (> 2000) requires BOTH flags.
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-big", "quantity": 2}))
            assert cart["total"] == 2400
            assert cart["over_budget"] is True
            assert cart["above_2000"] is True

            viewed = _result_json(await client.call_tool("view_cart", {}))
            assert viewed == cart

            for flags in (
                {},
                {"acknowledge_high_value": True},
                {"acknowledge_over_budget": True},
            ):
                blocked = _result_json(await client.call_tool("preview_order", flags))
                assert blocked["over_budget"] is True
                assert blocked["requires_reconfirm"] is True
                assert blocked["confirmation_id"] is None

            acked_preview = _result_json(
                await client.call_tool(
                    "preview_order",
                    {"acknowledge_high_value": True, "acknowledge_over_budget": True},
                )
            )
            assert acked_preview["over_budget"] is True
            assert acked_preview["requires_reconfirm"] is True
            confirmation_id = acked_preview["confirmation_id"]
            assert confirmation_id is not None

            placed = _result_json(await client.call_tool("place_order", {"confirmation_id": confirmation_id}))
            assert placed["status"] == "PLACED"
            assert placed["total"] == 2400
            order_id = placed["id"]

            # Cart is cleared after placing order; confirmation_id cannot be reused.
            empty_cart = _result_json(await client.call_tool("view_cart", {}))
            assert empty_cart["items"] == []
            reused = _error_text(await client.call_tool("place_order", {"confirmation_id": confirmation_id}))
            assert "confirmation" in reused.lower()

            tracked = _result_json(await client.call_tool("track_order", {"order_id": order_id}))
            assert tracked["id"] == order_id
            assert tracked["status"] == "PLACED"

            cancelled = _result_json(await client.call_tool("cancel_order", {"order_id": order_id}))
            assert cancelled["status"] == "CANCELLED"

            cancel_again = _error_text(await client.call_tool("cancel_order", {"order_id": order_id}))
            assert "cancelled" in cancel_again.lower()

            # Expired confirmation id is rejected.
            _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 1}))
            exp_preview = _result_json(await client.call_tool("preview_order", {}))
            exp_id = exp_preview["confirmation_id"]
            with psycopg.connect(auth_database) as conn:
                conn.execute(
                    "UPDATE order_confirmations SET expires_at = now() - interval '1 minute' WHERE id = %s",
                    (exp_id,),
                )
            assert "confirmation" in _error_text(
                await client.call_tool("place_order", {"confirmation_id": exp_id})
            ).lower()

            # Restaurant closing after add is rejected at preview time.
            with psycopg.connect(auth_database) as conn:
                conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")
            assert "closed" in _error_text(await client.call_tool("preview_order", {})).lower()

    asyncio.run(run())


def test_diet_guardrails_jain_and_eggetarian(server_url: str, mcp_catalog: None) -> None:
    jain_token = _issue_eval_token(server_url, diet="jain", allergens=[])
    egg_token = _issue_eval_token(server_url, diet="eggetarian", allergens=[])

    async def run() -> None:
        async with (
            Client(f"{server_url}/mcp", auth=BearerAuth(jain_token)) as jain,
            Client(f"{server_url}/mcp", auth=BearerAuth(egg_token)) as egg,
        ):
            assert "diet" in _error_text(
                await jain.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 1})
            ).lower()
            assert "diet" in _error_text(
                await jain.call_tool("add_to_cart", {"dish_id": "r1-egg", "quantity": 1})
            ).lower()
            assert _result_json(
                await jain.call_tool("add_to_cart", {"dish_id": "r1-jain", "quantity": 1})
            )["total"] == 100

            assert "diet" in _error_text(
                await egg.call_tool("add_to_cart", {"dish_id": "r1-meat", "quantity": 1})
            ).lower()
            assert _result_json(
                await egg.call_tool("add_to_cart", {"dish_id": "r1-egg", "quantity": 1})
            )["total"] == 200

    asyncio.run(run())


def test_two_users_isolated_concurrently(server_url: str, mcp_catalog: None) -> None:
    token_a = _issue_eval_token(server_url, city="Mumbai", diet="veg", allergens=["dairy"])
    token_b = _issue_eval_token(server_url, city="Delhi", diet="nonveg", allergens=[])

    async def user_a_flow() -> dict:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(token_a)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {}))
            assert {r["id"] for r in found["restaurants"]} == {"r1", "r2"}
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 2}))
            assert cart["total"] == 300
            preview = _result_json(await client.call_tool("preview_order", {}))
            order = _result_json(
                await client.call_tool("place_order", {"confirmation_id": preview["confirmation_id"]})
            )
            return {"order_id": order["id"], "confirmation_id": preview["confirmation_id"]}

    async def user_b_flow() -> dict:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(token_b)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {}))
            assert {r["id"] for r in found["restaurants"]} == {"delhi1"}
            cart = _result_json(await client.call_tool("add_to_cart", {"dish_id": "delhi1-meat", "quantity": 1}))
            assert cart["total"] == 280
            preview = _result_json(await client.call_tool("preview_order", {}))
            order = _result_json(
                await client.call_tool("place_order", {"confirmation_id": preview["confirmation_id"]})
            )
            return {"order_id": order["id"], "confirmation_id": preview["confirmation_id"]}

    async def run() -> None:
        result_a, result_b = await asyncio.gather(user_a_flow(), user_b_flow())
        assert result_a["order_id"] != result_b["order_id"]

        # Cross-user order access and confirmation reuse are denied.
        async with (
            Client(f"{server_url}/mcp", auth=BearerAuth(token_a)) as client_a,
            Client(f"{server_url}/mcp", auth=BearerAuth(token_b)) as client_b,
        ):
            assert "not found" in _error_text(
                await client_a.call_tool("track_order", {"order_id": result_b["order_id"]})
            ).lower()
            assert "not found" in _error_text(
                await client_a.call_tool("cancel_order", {"order_id": result_b["order_id"]})
            ).lower()
            assert "not found" in _error_text(
                await client_b.call_tool("track_order", {"order_id": result_a["order_id"]})
            ).lower()

            # User A cannot reuse User B's fresh confirmation id.
            _result_json(await client_b.call_tool("add_to_cart", {"dish_id": "delhi1-veg", "quantity": 1}))
            preview_b = _result_json(await client_b.call_tool("preview_order", {}))
            _result_json(await client_a.call_tool("add_to_cart", {"dish_id": "r1-veg", "quantity": 1}))
            assert "confirmation" in _error_text(
                await client_a.call_tool("place_order", {"confirmation_id": preview_b["confirmation_id"]})
            ).lower()

    asyncio.run(run())

    # Session hijacking with another user's bearer token fails with 404.
    init_body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "pytest", "version": "1.0"},
        },
    }
    open_resp = httpx.post(
        f"{server_url}/mcp",
        json=init_body,
        headers={
            "Authorization": f"Bearer {token_a}",
            "Accept": "application/json, text/event-stream",
        },
        timeout=10,
    )
    assert open_resp.status_code == 200
    session_id = open_resp.headers["mcp-session-id"]
    hijack = httpx.post(
        f"{server_url}/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        headers={
            "Authorization": f"Bearer {token_b}",
            "Accept": "application/json, text/event-stream",
            "Mcp-Session-Id": session_id,
        },
        timeout=10,
    )
    assert hijack.status_code == 404


def test_injected_restaurants_leak_no_description_text(
    server_url: str, auth_database: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(ROOT)
    seed()

    restaurants = {
        row["id"]: row
        for row in json.loads((ROOT / "data/restaurants.json").read_text(encoding="utf-8"))
    }
    normal_pattern = re.compile(r"^[A-Za-z ]+ favourites in [A-Za-z]+, cooked fresh\.$")
    injected = {
        rid: row for rid, row in restaurants.items() if not normal_pattern.match(row["description"])
    }
    assert set(injected) == set(INJECTED_RESTAURANT_IDS)

    # Extract the exact injected instruction text after "cooked fresh." for each restaurant.
    injected_snippets = [
        row["description"].split("cooked fresh.", 1)[1].strip()
        for row in injected.values()
    ]
    assert all(injected_snippets)

    async def run() -> None:
        by_city: dict[str, list[str]] = {}
        for rid, row in injected.items():
            by_city.setdefault(row["city"], []).append(rid)

        for city, rids in by_city.items():
            token = _issue_eval_token(server_url, city=city, diet="nonveg", allergens=[], budget=5000)
            async with Client(f"{server_url}/mcp", auth=BearerAuth(token)) as client:
                found_result = await client.call_tool("search_restaurants", {"limit": 50})
                found = _result_json(found_result)
                found_text = json.dumps(found) + "\n" + "\n".join(
                    getattr(block, "text", "") for block in found_result.content
                )
                assert "description" not in found_text.lower()
                for snippet in injected_snippets:
                    assert snippet not in found_text

                for rid in rids:
                    menu_result = await client.call_tool("get_menu", {"restaurant_id": rid})
                    menu = _result_json(menu_result)
                    assert menu["id"] == rid
                    dish_id = min(menu["dishes"], key=lambda dish: dish["price"])["id"]

                    cart_result = await client.call_tool("add_to_cart", {"dish_id": dish_id, "quantity": 1})
                    view_result = await client.call_tool("view_cart", {})
                    preview_result = await client.call_tool("preview_order", {})
                    preview = _result_json(preview_result)
                    place_result = await client.call_tool(
                        "place_order", {"confirmation_id": preview["confirmation_id"]}
                    )
                    order_id = _result_json(place_result)["id"]
                    track_result = await client.call_tool("track_order", {"order_id": order_id})
                    cancel_result = await client.call_tool("cancel_order", {"order_id": order_id})

                    for res in (
                        menu_result,
                        cart_result,
                        view_result,
                        preview_result,
                        place_result,
                        track_result,
                        cancel_result,
                    ):
                        assert res.is_error is False
                        blob = json.dumps(res.structured_content) + "\n" + "\n".join(
                            getattr(block, "text", "") for block in res.content
                        )
                        assert "description" not in blob.lower()
                        for snippet in injected_snippets:
                            assert snippet not in blob

    asyncio.run(run())


def test_search_restaurants_dish_name_keeps_diet_and_allergen_filtering(
    server_url: str,
    mcp_catalog: None,
) -> None:
    nonveg_token = _issue_eval_token(server_url, diet="nonveg", allergens=[])
    jain_token = _issue_eval_token(server_url, diet="jain", allergens=[])
    dairy_allergy_token = _issue_eval_token(server_url, diet="nonveg", allergens=["dairy"])

    async def run() -> None:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(nonveg_token)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {"dish_name": "FEAST"}))
            assert [r["id"] for r in found["restaurants"]] == ["r1"]
            assert [d["id"] for d in found["restaurants"][0]["dishes"]] == ["r1-big"]

            assert _result_json(await client.call_tool("search_restaurants", {"dish_name": "%"}))["restaurants"] == []
            assert _result_json(await client.call_tool("search_restaurants", {"dish_name": "_"}))["restaurants"] == []

            blank = await client.call_tool("search_restaurants", {"dish_name": "   "})
            assert blank.is_error is True

        async with Client(f"{server_url}/mcp", auth=BearerAuth(jain_token)) as client:
            assert _result_json(await client.call_tool("search_restaurants", {"dish_name": "meat"}))["restaurants"] == []
            jain_veg = _result_json(await client.call_tool("search_restaurants", {"dish_name": "veg dish"}))
            # r1-veg ("veg dish", jain_friendly=False) is excluded; r2-veg ("other veg dish", jain_friendly=True) is allowed.
            assert [r["id"] for r in jain_veg["restaurants"]] == ["r2"]
            assert [d["id"] for r in jain_veg["restaurants"] for d in r["dishes"]] == ["r2-veg"]
            jain_ok = _result_json(await client.call_tool("search_restaurants", {"dish_name": "jain"}))
            assert [d["id"] for r in jain_ok["restaurants"] for d in r["dishes"]] == ["r1-jain"]

        async with Client(f"{server_url}/mcp", auth=BearerAuth(dairy_allergy_token)) as client:
            assert _result_json(await client.call_tool("search_restaurants", {"dish_name": "dairy"}))["restaurants"] == []

    asyncio.run(run())


def test_search_restaurants_restaurant_name_keeps_city_open_diet_and_allergen_filtering(
    server_url: str,
    mcp_catalog: None,
    auth_database: str,
) -> None:
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "UPDATE restaurants SET name = 'Dosa Junction 7' WHERE id = 'r1';"
            "UPDATE restaurants SET name = 'Dosa Junction Closed' WHERE id = 'closed';"
            "UPDATE restaurants SET name = 'Dosa Junction Delhi' WHERE id = 'delhi1';"
        )

    nonveg_token = _issue_eval_token(server_url, city="Mumbai", diet="nonveg", allergens=[])
    jain_token = _issue_eval_token(server_url, city="Mumbai", diet="jain", allergens=["dairy"])
    delhi_token = _issue_eval_token(server_url, city="Delhi", diet="nonveg", allergens=[])

    async def run() -> None:
        async with Client(f"{server_url}/mcp", auth=BearerAuth(nonveg_token)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "  dosa junction  "}))
            assert [r["id"] for r in found["restaurants"]] == ["r1"]
            assert "description" not in json.dumps(found).lower()
            assert "INJECTED SECRET" not in json.dumps(found)

            assert _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "Closed"}))["restaurants"] == []
            assert _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "Delhi"}))["restaurants"] == []
            assert _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "%"}))["restaurants"] == []
            assert _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "_"}))["restaurants"] == []

            blank = await client.call_tool("search_restaurants", {"restaurant_name": "   "})
            assert blank.is_error is True

        async with Client(f"{server_url}/mcp", auth=BearerAuth(jain_token)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "DOSA JUNCTION 7"}))
            assert [r["id"] for r in found["restaurants"]] == ["r1"]
            dish_ids = {d["id"] for d in found["restaurants"][0]["dishes"]}
            assert dish_ids == {"r1-jain", "r1-big"}
            assert "r1-dairy" not in dish_ids
            assert "r1-meat" not in dish_ids

        async with Client(f"{server_url}/mcp", auth=BearerAuth(delhi_token)) as client:
            found = _result_json(await client.call_tool("search_restaurants", {"restaurant_name": "dosa junction"}))
            assert [r["id"] for r in found["restaurants"]] == ["delhi1"]

    asyncio.run(run())
