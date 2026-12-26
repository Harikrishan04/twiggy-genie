"""Order lifecycle, consent confirmation, isolation, and concurrency tests against real Postgres."""

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from threading import Barrier
from uuid import UUID, uuid4

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import services
from test_auth import auth_database, bearer, client, eval_token  # noqa: F401


@pytest.fixture
def order_catalog(auth_database: str) -> None:
    with psycopg.connect(auth_database) as conn:
        for rid, city, opened, lat in [
            ("r1", "Mumbai", True, 19.076),
            ("r2", "Mumbai", True, 19.076),
            ("far", "Mumbai", True, 19.176),
            ("other_city", "Delhi", True, 28.6139),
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
            ("r1-200", "r1", "two hundred", "veg", True, [], 200, 15),
            ("r1-re", "r1", "single rupee", "veg", True, [], 1, 5),
            ("r2-veg", "r2", "other veg dish", "veg", True, [], 180, 15),
            ("far-fast", "far", "fast dish", "veg", True, [], 100, 10),
            ("far-slow", "far", "slow dish", "veg", True, [], 120, 25),
            ("delhi-veg", "other_city", "delhi dish", "veg", True, [], 100, 15),
        ]
        for did, rid, name, veg_type, jain, allergens, price, prep in dishes:
            conn.execute(
                "INSERT INTO dishes VALUES (%s,%s,%s,%s,%s,1,%s,%s,%s,4.5)",
                (did, rid, name, veg_type, jain, allergens, price, prep),
            )


def _auth(client: TestClient, **changes: object) -> dict[str, str]:
    defaults = {"city": "Mumbai", "diet": "nonveg", "allergens": [], "budget": 500}
    return bearer(eval_token(client, **(defaults | changes)))


def _user_id(client: TestClient, headers: dict[str, str]) -> UUID:
    return UUID(client.get("/api/profile", headers=headers).json()["id"])


def _add(client: TestClient, headers: dict[str, str], dish_id: str, quantity: int = 1) -> None:
    response = client.post(
        "/api/cart/items", headers=headers, json={"dish_id": dish_id, "quantity": quantity},
    )
    assert response.status_code == 200


def _preview(
    client: TestClient,
    headers: dict[str, str],
    *,
    acknowledge_high_value: bool | None = None,
    acknowledge_over_budget: bool | None = None,
):
    payload: dict[str, bool] = {}
    if acknowledge_high_value is not None:
        payload["acknowledge_high_value"] = acknowledge_high_value
    if acknowledge_over_budget is not None:
        payload["acknowledge_over_budget"] = acknowledge_over_budget
    if not payload:
        return client.post("/api/orders/preview", headers=headers)
    return client.post("/api/orders/preview", headers=headers, json=payload)


def _place(client: TestClient, headers: dict[str, str], confirmation_id: str):
    return client.post(
        "/api/orders", headers=headers, json={"confirmation_id": confirmation_id},
    )


def _order_count(db_url: str) -> int:
    with psycopg.connect(db_url) as conn:
        return conn.execute("SELECT count(*) FROM orders").fetchone()[0]


def _confirmation_count(db_url: str) -> int:
    with psycopg.connect(db_url) as conn:
        return conn.execute("SELECT count(*) FROM order_confirmations").fetchone()[0]


def _backdate_order(db_url: str, order_id: str, seconds: int) -> None:
    with psycopg.connect(db_url) as conn:
        placed_at = conn.execute(
            """UPDATE orders
               SET placed_at = now() - make_interval(secs => %s)
               WHERE id = %s
               RETURNING placed_at""",
            (seconds, order_id),
        ).fetchone()[0]
        for status, offset in services.ORDER_STATUS_STEPS:
            conn.execute(
                "UPDATE order_events SET occurred_at = %s WHERE order_id = %s AND status = %s",
                (placed_at + offset, order_id, status),
            )


def test_preview_returns_summary_eta_budget_and_5min_confirmation(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client, budget=200)
    _add(client, headers, "far-fast", 1)
    _add(client, headers, "far-slow", 1)

    unacked = _preview(client, headers)
    assert unacked.status_code == 200
    assert "description" not in unacked.text.lower()
    assert "INJECTED SECRET" not in unacked.text
    unacked_body = unacked.json()
    expected_eta = 25 + round(6371.0 * math.pi / 180.0 * 0.1 * 4.0)
    assert unacked_body["restaurant_id"] == "far"
    assert unacked_body["items"] == [
        {"dish_id": "far-fast", "name": "fast dish", "unit_price": 100, "quantity": 1, "line_total": 100},
        {"dish_id": "far-slow", "name": "slow dish", "unit_price": 120, "quantity": 1, "line_total": 120},
    ]
    assert unacked_body["total"] == 220
    assert unacked_body["eta_minutes"] == expected_eta
    assert unacked_body["over_budget"] is True
    assert unacked_body["requires_reconfirm"] is False
    assert unacked_body["confirmation_id"] is None
    assert unacked_body["expires_at"] is None
    assert _confirmation_count(auth_database) == 0

    response = _preview(client, headers, acknowledge_over_budget=True)
    assert response.status_code == 200
    assert "description" not in response.text.lower()
    assert "INJECTED SECRET" not in response.text

    body = response.json()
    assert body["total"] == 220
    assert body["eta_minutes"] == expected_eta
    assert body["over_budget"] is True
    assert body["requires_reconfirm"] is False
    assert body["confirmation_id"] is not None

    with psycopg.connect(auth_database) as conn:
        row = conn.execute(
            "SELECT created_at, expires_at, used, total, requires_reconfirm "
            "FROM order_confirmations WHERE id = %s",
            (body["confirmation_id"],),
        ).fetchone()
    assert row is not None
    created_at, expires_at, used, total, requires_reconfirm = row
    assert expires_at - created_at == timedelta(minutes=5)
    assert datetime.fromisoformat(body["expires_at"]) == expires_at
    assert used is False
    assert total == 220
    assert requires_reconfirm is False

    # Clearing budget disables over_budget and removes the budget acknowledgement requirement.
    assert client.patch("/api/profile", headers=headers, json={"default_budget": None}).status_code == 200
    cleared = _preview(client, headers).json()
    assert cleared["over_budget"] is False
    assert cleared["confirmation_id"] is not None


def test_preview_empty_cart_fails_without_confirmation(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    assert _preview(client, headers).status_code == 400
    assert _confirmation_count(auth_database) == 0


def test_high_value_boundary_requires_acknowledgement(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client, budget=2500)
    _add(client, headers, "r1-200", 10)  # total = 2000

    at_limit = _preview(client, headers)
    assert at_limit.status_code == 200
    assert at_limit.json()["total"] == 2000
    assert at_limit.json()["requires_reconfirm"] is False
    assert at_limit.json()["confirmation_id"] is not None
    assert _confirmation_count(auth_database) == 1

    _add(client, headers, "r1-re", 1)  # total = 2001
    unacked = _preview(client, headers)
    assert unacked.status_code == 200
    unacked_body = unacked.json()
    assert unacked_body["total"] == 2001
    assert unacked_body["requires_reconfirm"] is True
    assert unacked_body["confirmation_id"] is None
    assert unacked_body["expires_at"] is None
    # No confirmation row is minted until acknowledged.
    assert _confirmation_count(auth_database) == 1

    acked = _preview(client, headers, acknowledge_high_value=True)
    assert acked.status_code == 200
    acked_body = acked.json()
    assert acked_body["requires_reconfirm"] is True
    assert acked_body["confirmation_id"] is not None
    assert acked_body["expires_at"] is not None
    assert _confirmation_count(auth_database) == 2

    placed = _place(client, headers, acked_body["confirmation_id"])
    assert placed.status_code == 201
    assert placed.json()["total"] == 2001


def test_budget_guard_under_equal_over_and_both_limits(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    # Under budget
    headers = _auth(client, budget=200)
    _add(client, headers, "r1-veg", 1)  # total = 150
    under = _preview(client, headers)
    assert under.status_code == 200
    under_body = under.json()
    assert under_body["total"] == 150
    assert under_body["over_budget"] is False
    assert under_body["requires_reconfirm"] is False
    assert under_body["confirmation_id"] is not None
    assert under_body["expires_at"] is not None
    assert _confirmation_count(auth_database) == 1

    # Equal to budget
    _add(client, headers, "r1-veg", 0)
    _add(client, headers, "r1-200", 1)  # total = 200
    equal = _preview(client, headers)
    assert equal.status_code == 200
    equal_body = equal.json()
    assert equal_body["total"] == 200
    assert equal_body["over_budget"] is False
    assert equal_body["requires_reconfirm"] is False
    assert equal_body["confirmation_id"] is not None
    assert equal_body["expires_at"] is not None
    assert _confirmation_count(auth_database) == 2

    # Over budget only (<= 2000)
    _add(client, headers, "r1-re", 1)  # total = 201
    for kwargs in ({}, {"acknowledge_high_value": True}):
        blocked = _preview(client, headers, **kwargs)
        assert blocked.status_code == 200
        blocked_body = blocked.json()
        assert blocked_body["total"] == 201
        assert blocked_body["over_budget"] is True
        assert blocked_body["requires_reconfirm"] is False
        assert blocked_body["confirmation_id"] is None
        assert blocked_body["expires_at"] is None
        assert _confirmation_count(auth_database) == 2

    over_acked = _preview(client, headers, acknowledge_over_budget=True)
    assert over_acked.status_code == 200
    over_acked_body = over_acked.json()
    assert over_acked_body["over_budget"] is True
    assert over_acked_body["requires_reconfirm"] is False
    assert over_acked_body["confirmation_id"] is not None
    assert over_acked_body["expires_at"] is not None
    assert _confirmation_count(auth_database) == 3

    # Over both default_budget and 2000
    _add(client, headers, "r1-200", 10)  # total = 2001 (with r1-re qty 1)
    for kwargs in (
        {},
        {"acknowledge_over_budget": True},
        {"acknowledge_high_value": True},
    ):
        blocked = _preview(client, headers, **kwargs)
        assert blocked.status_code == 200
        blocked_body = blocked.json()
        assert blocked_body["total"] == 2001
        assert blocked_body["over_budget"] is True
        assert blocked_body["requires_reconfirm"] is True
        assert blocked_body["confirmation_id"] is None
        assert blocked_body["expires_at"] is None
        assert _confirmation_count(auth_database) == 3

    both_acked = _preview(
        client,
        headers,
        acknowledge_high_value=True,
        acknowledge_over_budget=True,
    )
    assert both_acked.status_code == 200
    both_acked_body = both_acked.json()
    assert both_acked_body["total"] == 2001
    assert both_acked_body["over_budget"] is True
    assert both_acked_body["requires_reconfirm"] is True
    assert both_acked_body["confirmation_id"] is not None
    assert both_acked_body["expires_at"] is not None
    assert _confirmation_count(auth_database) == 4

    with psycopg.connect(auth_database) as conn:
        requires_reconfirm = conn.execute(
            "SELECT requires_reconfirm FROM order_confirmations WHERE id = %s",
            (both_acked_body["confirmation_id"],),
        ).fetchone()[0]
    assert requires_reconfirm is True

    placed = _place(client, headers, both_acked_body["confirmation_id"])
    assert placed.status_code == 201
    assert placed.json()["total"] == 2001


def test_place_order_creates_snapshot_and_clears_cart(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    _add(client, headers, "r1-veg", 2)
    preview = _preview(client, headers).json()

    placed = _place(client, headers, preview["confirmation_id"])
    assert placed.status_code == 201
    assert "description" not in placed.text.lower()
    assert "INJECTED SECRET" not in placed.text

    order = placed.json()
    assert order["restaurant_id"] == "r1"
    assert order["confirmation_id"] == preview["confirmation_id"]
    assert order["total"] == 300
    assert order["status"] == "PLACED"
    assert order["items"] == [
        {"dish_id": "r1-veg", "name": "veg dish", "unit_price": 150, "quantity": 2, "line_total": 300},
    ]
    assert [event["status"] for event in order["events"]] == ["PLACED"]

    # Cart is cleared in the same transaction.
    cart = client.get("/api/cart", headers=headers).json()
    assert cart["items"] == []
    assert cart["restaurant_id"] is None
    assert cart["total"] == 0

    # Later dish price changes do not alter the placed order snapshot.
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 999 WHERE id = 'r1-veg'")
    tracked = client.get(f"/api/orders/{order['id']}", headers=headers)
    assert tracked.status_code == 200
    assert tracked.json()["items"][0]["unit_price"] == 150
    assert tracked.json()["total"] == 300


def test_missing_expired_reused_and_other_users_confirmation_ids_rejected(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    first = _auth(client)
    second = _auth(client)
    _add(client, first, "r1-veg", 1)
    _add(client, second, "r1-veg", 1)

    # Missing id
    assert _place(client, first, str(uuid4())).status_code == 409

    # Other user's id (even with identical cart)
    first_preview = _preview(client, first).json()
    assert _place(client, second, first_preview["confirmation_id"]).status_code == 409
    assert _order_count(auth_database) == 0

    # Expired id
    with psycopg.connect(auth_database) as conn:
        conn.execute(
            "UPDATE order_confirmations SET expires_at = now() - interval '1 second' WHERE id = %s",
            (first_preview["confirmation_id"],),
        )
    assert _place(client, first, first_preview["confirmation_id"]).status_code == 409
    assert _order_count(auth_database) == 0

    # Valid id works once; reusing it fails even if cart is refilled identically.
    fresh = _preview(client, first).json()
    assert _place(client, first, fresh["confirmation_id"]).status_code == 201
    _add(client, first, "r1-veg", 1)
    assert _place(client, first, fresh["confirmation_id"]).status_code == 409
    assert _order_count(auth_database) == 1


def test_two_simultaneous_place_order_calls_create_one_order(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    user_id = _user_id(client, headers)
    _add(client, headers, "r1-veg", 2)
    confirmation_id = UUID(_preview(client, headers).json()["confirmation_id"])
    barrier = Barrier(2)

    def place(_: int) -> int:
        barrier.wait()
        try:
            services.place_order(user_id, services.PlaceOrderInput(confirmation_id=confirmation_id))
            return 201
        except services.ServiceError as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(place, [0, 1]))

    assert sorted(results) == [201, 409]
    assert _order_count(auth_database) == 1
    assert client.get("/api/cart", headers=headers).json()["items"] == []


def test_cart_or_price_change_after_preview_fails_and_rolls_back(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    # Quantity change
    headers = _auth(client)
    _add(client, headers, "r1-veg", 1)
    cid = _preview(client, headers).json()["confirmation_id"]
    _add(client, headers, "r1-veg", 2)
    assert _place(client, headers, cid).status_code == 409
    assert _order_count(auth_database) == 0

    # Price change (single item)
    cid = _preview(client, headers).json()["confirmation_id"]
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 200 WHERE id = 'r1-veg'")
    assert _place(client, headers, cid).status_code == 409
    assert _order_count(auth_database) == 0
    assert len(client.get("/api/cart", headers=headers).json()["items"]) == 1

    # Offsetting price changes keeping total identical still fail
    _add(client, headers, "r1-jain", 2)  # 2*200 + 2*100 = 600
    cid = client.post("/api/orders/preview", headers=headers, json={"acknowledge_over_budget": True}).json()["confirmation_id"]
    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE dishes SET price = 250 WHERE id = 'r1-veg'")
        conn.execute("UPDATE dishes SET price = 50 WHERE id = 'r1-jain'")
    assert _place(client, headers, cid).status_code == 409
    assert _order_count(auth_database) == 0


def test_restaurant_closed_after_preview_blocks_preview_and_place(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    _add(client, headers, "r1-veg", 1)
    cid = _preview(client, headers).json()["confirmation_id"]

    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")

    assert _preview(client, headers).status_code == 409
    assert _place(client, headers, cid).status_code == 409
    assert _order_count(auth_database) == 0
    assert len(client.get("/api/cart", headers=headers).json()["items"]) == 1
    with psycopg.connect(auth_database) as conn:
        used = conn.execute(
            "SELECT used FROM order_confirmations WHERE id = %s", (cid,),
        ).fetchone()[0]
    assert used is False


@pytest.mark.parametrize("initial_profile,dish_id,change,expected_status", [
    ({"diet": "nonveg"}, "r1-egg", {"diet": "veg"}, 400),
    ({"diet": "veg"}, "r1-veg", {"diet": "jain"}, 400),
    ({"diet": "nonveg"}, "r1-meat", {"diet": "eggetarian"}, 400),
    ({"diet": "nonveg", "allergens": []}, "r1-dairy", {"allergens": ["dairy"]}, 400),
    ({"city": "Mumbai"}, "r1-veg", {"city": "Delhi"}, 404),
])
def test_profile_change_after_preview_blocks_place(
    client: TestClient,
    order_catalog: None,
    auth_database: str,
    initial_profile: dict,
    dish_id: str,
    change: dict,
    expected_status: int,
) -> None:
    headers = _auth(client, **initial_profile)
    _add(client, headers, dish_id, 1)
    cid = _preview(client, headers).json()["confirmation_id"]

    assert client.patch("/api/profile", headers=headers, json=change).status_code == 200
    assert _preview(client, headers).status_code == expected_status
    assert _place(client, headers, cid).status_code == expected_status
    assert _order_count(auth_database) == 0
    assert len(client.get("/api/cart", headers=headers).json()["items"]) == 1


@pytest.mark.parametrize("initial_budget,new_budget", [
    (500, 100),   # budget lowered below the total
    (None, 100),  # budget set from null to below the total
    (500, 0),     # budget set to 0
])
def test_budget_change_after_preview_fails_and_requires_repreview(
    client: TestClient,
    order_catalog: None,
    auth_database: str,
    initial_budget: int | None,
    new_budget: int,
) -> None:
    headers = _auth(client, budget=500)
    if initial_budget is None:
        assert client.patch("/api/profile", headers=headers, json={"default_budget": None}).status_code == 200
    _add(client, headers, "r1-veg", 1)  # total = 150
    expected_cart = client.get("/api/cart", headers=headers).json()

    preview = _preview(client, headers)
    assert preview.status_code == 200
    preview_body = preview.json()
    assert preview_body["over_budget"] is False
    cid = preview_body["confirmation_id"]
    assert cid is not None

    assert client.patch("/api/profile", headers=headers, json={"default_budget": new_budget}).status_code == 200

    assert _place(client, headers, cid).status_code == 409
    assert _order_count(auth_database) == 0
    cart_after = client.get("/api/cart", headers=headers).json()
    assert cart_after["restaurant_id"] == expected_cart["restaurant_id"]
    assert cart_after["items"] == expected_cart["items"]
    assert cart_after["total"] == expected_cart["total"]

    with psycopg.connect(auth_database) as conn:
        used = conn.execute(
            "SELECT used FROM order_confirmations WHERE id = %s", (cid,),
        ).fetchone()[0]
    assert used is False

    repreview = _preview(client, headers)
    assert repreview.status_code == 200
    repreview_body = repreview.json()
    assert repreview_body["over_budget"] is True
    assert repreview_body["confirmation_id"] is None
    assert repreview_body["expires_at"] is None

    acked = _preview(client, headers, acknowledge_over_budget=True)
    assert acked.status_code == 200
    acked_body = acked.json()
    assert acked_body["over_budget"] is True
    assert acked_body["confirmation_id"] is not None
    assert acked_body["expires_at"] is not None


def test_track_order_advances_through_all_statuses_without_duplicates(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    _add(client, headers, "r1-veg", 1)
    cid = _preview(client, headers).json()["confirmation_id"]
    order_id = _place(client, headers, cid).json()["id"]

    steps = [
        (0, "PLACED", ["PLACED"]),
        (30, "ACCEPTED", ["PLACED", "ACCEPTED"]),
        (90, "PREPARING", ["PLACED", "ACCEPTED", "PREPARING"]),
        (180, "OUT_FOR_DELIVERY", ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY"]),
        (300, "DELIVERED", ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]),
        (900, "DELIVERED", ["PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED"]),
    ]
    for seconds, expected_status, expected_events in steps:
        _backdate_order(auth_database, order_id, seconds)
        tracked = client.get(f"/api/orders/{order_id}", headers=headers)
        assert tracked.status_code == 200
        body = tracked.json()
        assert body["status"] == expected_status
        assert [event["status"] for event in body["events"]] == expected_events

    # Skipping intermediate reads still records every intermediate event.
    _add(client, headers, "r1-jain", 1)
    cid2 = _preview(client, headers).json()["confirmation_id"]
    order2_id = _place(client, headers, cid2).json()["id"]
    _backdate_order(auth_database, order2_id, 301)
    body2 = client.get(f"/api/orders/{order2_id}", headers=headers).json()
    assert body2["status"] == "DELIVERED"
    assert [event["status"] for event in body2["events"]] == [
        "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED",
    ]


def test_cancel_order_rules_and_elapsed_time_enforcement(
    client: TestClient, order_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)

    # Cancel while PLACED
    _add(client, headers, "r1-veg", 1)
    o1 = _place(client, headers, _preview(client, headers).json()["confirmation_id"]).json()["id"]
    cancelled = client.post(f"/api/orders/{o1}/cancel", headers=headers)
    assert cancelled.status_code == 200
    assert cancelled.json()["status"] == "CANCELLED"
    assert [e["status"] for e in cancelled.json()["events"]] == ["PLACED", "CANCELLED"]
    # Cancelling again fails.
    assert client.post(f"/api/orders/{o1}/cancel", headers=headers).status_code == 409
    # Cancelled orders never advance even after delivery threshold passes.
    _backdate_order(auth_database, o1, 600)
    assert client.get(f"/api/orders/{o1}", headers=headers).json()["status"] == "CANCELLED"

    # Cancel while ACCEPTED (after advancing by elapsed time)
    _add(client, headers, "r1-veg", 1)
    o2 = _place(client, headers, _preview(client, headers).json()["confirmation_id"]).json()["id"]
    _backdate_order(auth_database, o2, 45)
    cancelled2 = client.post(f"/api/orders/{o2}/cancel", headers=headers)
    assert cancelled2.status_code == 200
    assert cancelled2.json()["status"] == "CANCELLED"
    assert [e["status"] for e in cancelled2.json()["events"]] == ["PLACED", "ACCEPTED", "CANCELLED"]

    # Cannot cancel once elapsed time reaches PREPARING / OUT_FOR_DELIVERY / DELIVERED
    # even if track_order was never called first.
    for seconds, expected_status in [
        (95, "PREPARING"),
        (190, "OUT_FOR_DELIVERY"),
        (310, "DELIVERED"),
    ]:
        _add(client, headers, "r1-veg", 1)
        oid = _place(client, headers, _preview(client, headers).json()["confirmation_id"]).json()["id"]
        _backdate_order(auth_database, oid, seconds)
        refused = client.post(f"/api/orders/{oid}/cancel", headers=headers)
        assert refused.status_code == 409
        assert client.get(f"/api/orders/{oid}", headers=headers).json()["status"] == expected_status


def test_other_users_order_cannot_be_tracked_or_cancelled(
    client: TestClient, order_catalog: None,
) -> None:
    first = _auth(client)
    second = _auth(client)
    _add(client, first, "r1-veg", 1)
    order_id = _place(client, first, _preview(client, first).json()["confirmation_id"]).json()["id"]

    assert client.get(f"/api/orders/{order_id}", headers=second).status_code == 404
    assert client.post(f"/api/orders/{order_id}/cancel", headers=second).status_code == 404
    assert client.get(f"/api/orders/{uuid4()}", headers=first).status_code == 404
    assert client.post(f"/api/orders/{uuid4()}/cancel", headers=first).status_code == 404
    # First user's order remains untouched.
    assert client.get(f"/api/orders/{order_id}", headers=first).json()["status"] == "PLACED"


def test_order_endpoints_require_auth_and_reject_invalid_inputs(
    client: TestClient, order_catalog: None,
) -> None:
    fake_id = str(uuid4())
    for headers in ({}, {"Authorization": "Bearer invalid"}):
        assert client.post("/api/orders/preview", headers=headers).status_code == 401
        assert client.post("/api/orders", headers=headers, json={"confirmation_id": fake_id}).status_code == 401
        assert client.get(f"/api/orders/{fake_id}", headers=headers).status_code == 401
        assert client.post(f"/api/orders/{fake_id}/cancel", headers=headers).status_code == 401

    headers = _auth(client)
    _add(client, headers, "r1-veg", 1)
    for bad in (
        {"acknowledge_high_value": "true"},
        {"acknowledge_high_value": 1},
        {"acknowledge_over_budget": "true"},
        {"acknowledge_over_budget": 1},
        {"user_id": fake_id},
    ):
        assert client.post("/api/orders/preview", headers=headers, json=bad).status_code == 422
    for bad in ({}, {"confirmation_id": "not-a-uuid"}, {"confirmation_id": fake_id, "user_id": fake_id}):
        assert client.post("/api/orders", headers=headers, json=bad).status_code == 422
    assert client.get("/api/orders/not-a-uuid", headers=headers).status_code == 422
    assert client.post("/api/orders/not-a-uuid/cancel", headers=headers).status_code == 422
