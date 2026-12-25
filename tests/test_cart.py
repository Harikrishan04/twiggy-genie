"""Cart guardrails, boundaries, isolation, and concurrency against real Postgres."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from uuid import UUID

import psycopg
import pytest
from fastapi.testclient import TestClient

from app import services
from test_auth import auth_database, bearer, client, eval_token  # noqa: F401


@pytest.fixture
def cart_catalog(auth_database: str) -> None:
    with psycopg.connect(auth_database) as conn:
        for rid, city, opened in [
            ("r1", "Mumbai", True),
            ("r2", "Mumbai", True),
            ("closed", "Mumbai", False),
            ("other_city", "Delhi", True),
        ]:
            conn.execute(
                "INSERT INTO restaurants VALUES (%s,%s,%s,'Indian',%s,19.076,72.8777,4.5,'all day',%s,2)",
                (rid, rid, city, "INJECTED SECRET DESCRIPTION", opened),
            )
        dishes = [
            ("r1-veg", "r1", "veg dish", "veg", False, [], 150),
            ("r1-jain", "r1", "jain dish", "veg", True, [], 100),
            ("r1-egg", "r1", "egg dish", "egg", True, [], 200),
            ("r1-meat", "r1", "meat dish", "nonveg", False, [], 300),
            ("r1-dairy", "r1", "dairy dish", "veg", True, ["dairy"], 120),
            ("r1-peanut", "r1", "peanut dish", "veg", True, ["peanut"], 120),
            ("r1-treenut", "r1", "treenut dish", "veg", True, ["tree_nut"], 120),
            ("r1-200", "r1", "two hundred", "veg", True, [], 200),
            ("r1-re", "r1", "single rupee", "veg", True, [], 1),
            ("r2-veg", "r2", "other veg dish", "veg", True, [], 180),
            ("closed-veg", "closed", "closed dish", "veg", True, [], 100),
            ("delhi-veg", "other_city", "delhi dish", "veg", True, [], 100),
        ]
        for did, rid, name, veg_type, jain, allergens, price in dishes:
            conn.execute(
                "INSERT INTO dishes VALUES (%s,%s,%s,%s,%s,1,%s,%s,15,4.5)",
                (did, rid, name, veg_type, jain, allergens, price),
            )


def _auth(client: TestClient, **changes: object) -> dict[str, str]:
    defaults = {"city": "Mumbai", "diet": "nonveg", "allergens": ["dairy"], "budget": 500}
    return bearer(eval_token(client, **(defaults | changes)))


def _user_id(client: TestClient, headers: dict[str, str]) -> UUID:
    return UUID(client.get("/api/profile", headers=headers).json()["id"])


def test_empty_cart_does_not_create_row(client: TestClient, cart_catalog: None, auth_database: str) -> None:
    headers = _auth(client)
    response = client.get("/api/cart", headers=headers)
    assert response.status_code == 200
    assert response.json() == {
        "restaurant_id": None,
        "items": [],
        "total": 0,
        "over_budget": False,
        "above_2000": False,
    }
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM carts").fetchone()[0] == 0


def test_add_sets_quantity_and_zero_removes(client: TestClient, cart_catalog: None, auth_database: str) -> None:
    headers = _auth(client)
    # Removing from a non-existent cart is a no-op and creates no cart row.
    noop = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-veg", "quantity": 0})
    assert noop.status_code == 200
    assert noop.json()["items"] == []
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM carts").fetchone()[0] == 0

    added = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-veg", "quantity": 2})
    assert added.status_code == 200
    assert "description" not in added.text.lower()
    assert "INJECTED SECRET" not in added.text
    assert added.json() == {
        "restaurant_id": "r1",
        "items": [{
            "dish_id": "r1-veg", "name": "veg dish",
            "unit_price": 150, "quantity": 2, "line_total": 300,
        }],
        "total": 300,
        "over_budget": False,
        "above_2000": False,
    }

    # Setting quantity overwrites (does not increment).
    updated = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-veg", "quantity": 3})
    assert updated.status_code == 200
    assert updated.json()["items"][0]["quantity"] == 3
    assert updated.json()["total"] == 450

    second = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 1})
    assert second.status_code == 200
    assert [item["dish_id"] for item in second.json()["items"]] == ["r1-jain", "r1-veg"]
    assert second.json()["total"] == 550
    assert second.json()["over_budget"] is True

    # Removing an item absent from the cart leaves existing items unchanged.
    missing = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-meat", "quantity": 0})
    assert missing.status_code == 200
    assert missing.json() == second.json()

    removed = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-veg", "quantity": 0})
    assert removed.status_code == 200
    assert [item["dish_id"] for item in removed.json()["items"]] == ["r1-jain"]
    assert removed.json()["total"] == 100
    assert removed.json()["over_budget"] is False

    # Emptying the cart allows switching to another restaurant.
    assert client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 0}).status_code == 200
    switched = client.post("/api/cart/items", headers=headers, json={"dish_id": "r2-veg", "quantity": 1})
    assert switched.status_code == 200
    assert switched.json()["restaurant_id"] == "r2"


def test_budget_and_above_2000_boundaries(client: TestClient, cart_catalog: None) -> None:
    headers = _auth(client, budget=2000)
    at_limit = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-200", "quantity": 10}).json()
    assert at_limit["total"] == 2000
    assert at_limit["over_budget"] is False
    assert at_limit["above_2000"] is False

    above = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-re", "quantity": 1}).json()
    assert above["total"] == 2001
    assert above["over_budget"] is True
    assert above["above_2000"] is True

    # Clearing budget disables over_budget while above_2000 stays true.
    assert client.patch("/api/profile", headers=headers, json={"default_budget": None}).status_code == 200
    view = client.get("/api/cart", headers=headers).json()
    assert view["over_budget"] is False
    assert view["above_2000"] is True

    # Budget of 0 flags any positive total as over_budget.
    zero_budget = _auth(client, budget=0)
    assert client.get("/api/cart", headers=zero_budget).json()["over_budget"] is False
    added = client.post("/api/cart/items", headers=zero_budget, json={"dish_id": "r1-re", "quantity": 1}).json()
    assert added["over_budget"] is True


@pytest.mark.parametrize("diet,allowed,blocked", [
    ("veg", ["r1-veg", "r1-jain"], ["r1-egg", "r1-meat"]),
    ("jain", ["r1-jain"], ["r1-veg", "r1-egg", "r1-meat"]),
    ("eggetarian", ["r1-veg", "r1-jain", "r1-egg"], ["r1-meat"]),
    ("nonveg", ["r1-veg", "r1-jain", "r1-egg", "r1-meat"], []),
])
def test_diet_guardrails_leave_cart_unchanged(
    client: TestClient, cart_catalog: None, diet: str, allowed: list[str], blocked: list[str],
) -> None:
    headers = _auth(client, diet=diet, allergens=[])
    for dish_id in allowed:
        assert client.post("/api/cart/items", headers=headers, json={"dish_id": dish_id, "quantity": 1}).status_code == 200
    before = client.get("/api/cart", headers=headers).json()
    for dish_id in blocked:
        response = client.post("/api/cart/items", headers=headers, json={"dish_id": dish_id, "quantity": 1})
        assert response.status_code == 400
        assert client.get("/api/cart", headers=headers).json() == before


def test_allergen_closed_unknown_other_city_and_second_restaurant_rejected(
    client: TestClient, cart_catalog: None,
) -> None:
    headers = _auth(client, diet="nonveg", allergens=["dairy"])
    seed = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 1})
    assert seed.status_code == 200
    before = seed.json()

    cases = [
        ("r1-dairy", 400),    # allergen conflict
        ("closed-veg", 409),  # closed restaurant
        ("missing-dish", 404),  # unknown dish
        ("delhi-veg", 404),   # other-city dish
        ("r2-veg", 409),      # second restaurant
    ]
    for dish_id, expected_status in cases:
        response = client.post("/api/cart/items", headers=headers, json={"dish_id": dish_id, "quantity": 1})
        assert response.status_code == expected_status
        assert client.get("/api/cart", headers=headers).json() == before


def test_restaurant_closing_after_add_blocks_updates_but_allows_removal(
    client: TestClient, cart_catalog: None, auth_database: str,
) -> None:
    headers = _auth(client)
    added = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 1})
    assert added.status_code == 200
    before = added.json()

    with psycopg.connect(auth_database) as conn:
        conn.execute("UPDATE restaurants SET is_open = false WHERE id = 'r1'")

    assert client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 2}).status_code == 409
    assert client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-veg", "quantity": 1}).status_code == 409
    assert client.get("/api/cart", headers=headers).json() == before

    removed = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 0})
    assert removed.status_code == 200
    assert removed.json()["items"] == []


@pytest.mark.parametrize("payload", [
    {"dish_id": "r1-jain", "quantity": -1},
    {"dish_id": "r1-jain", "quantity": 1.5},
    {"dish_id": "r1-jain", "quantity": True},
    {"dish_id": "r1-jain", "quantity": False},
    {"dish_id": "r1-jain", "quantity": "1"},
    {"dish_id": "r1-jain", "quantity": 51},
    {"dish_id": "r1-jain"},
    {"dish_id": "", "quantity": 1},
    {"dish_id": "r1-\x00jain", "quantity": 1},
    {"dish_id": "\x00", "quantity": 0},
    {"dish_id": "r1-jain", "quantity": 1, "price": 0},
])
def test_invalid_inputs_leave_cart_unchanged(
    client: TestClient, cart_catalog: None, payload: dict,
) -> None:
    headers = _auth(client)
    before = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 1}).json()
    response = client.post("/api/cart/items", headers=headers, json=payload)
    assert response.status_code == 422
    assert client.get("/api/cart", headers=headers).json() == before


def test_cart_requires_authentication(client: TestClient, cart_catalog: None) -> None:
    for headers in ({}, {"Authorization": "Bearer invalid"}):
        assert client.get("/api/cart", headers=headers).status_code == 401
        assert client.post(
            "/api/cart/items", headers=headers, json={"dish_id": "r1-jain", "quantity": 1},
        ).status_code == 401


def test_cross_user_isolation(client: TestClient, cart_catalog: None) -> None:
    first, second = _auth(client), _auth(client)
    second_id = str(_user_id(client, second))
    second_cart = client.post("/api/cart/items", headers=second, json={"dish_id": "r2-veg", "quantity": 2}).json()

    assert client.get(f"/api/cart/{second_id}", headers=first).status_code == 404
    assert client.get("/api/cart", headers=first, params={"user_id": second_id}).json()["items"] == []
    for extra in ("user_id", "cart_id"):
        bad = client.post(
            "/api/cart/items", headers=first,
            json={"dish_id": "r1-jain", "quantity": 1, extra: second_id},
        )
        assert bad.status_code == 422

    client.post("/api/cart/items", headers=first, params={"user_id": second_id}, json={"dish_id": "r1-jain", "quantity": 1})
    # Removing the same dish_id as user 1 cannot affect user 2's cart.
    client.post("/api/cart/items", headers=first, json={"dish_id": "r2-veg", "quantity": 0})
    assert client.get("/api/cart", headers=second).json() == second_cart


def test_concurrent_adds_from_different_restaurants_keep_single_restaurant(
    client: TestClient, cart_catalog: None,
) -> None:
    headers = _auth(client)
    user_id = _user_id(client, headers)
    barrier = Barrier(2)

    def add(dish_id: str) -> int | str:
        barrier.wait()
        try:
            services.add_to_cart(user_id, services.CartItemInput(dish_id=dish_id, quantity=1))
            return dish_id
        except services.ServiceError as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(add, ["r1-veg", "r2-veg"]))

    assert 409 in results
    winners = [item for item in results if isinstance(item, str)]
    assert len(winners) == 1
    cart = client.get("/api/cart", headers=headers).json()
    assert [item["dish_id"] for item in cart["items"]] == winners


def test_concurrent_adds_from_same_restaurant_keep_both_items(
    client: TestClient, cart_catalog: None,
) -> None:
    headers = _auth(client)
    user_id = _user_id(client, headers)
    barrier = Barrier(2)

    def add(dish_id: str) -> services.Cart:
        barrier.wait()
        return services.add_to_cart(user_id, services.CartItemInput(dish_id=dish_id, quantity=2))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(add, ["r1-veg", "r1-jain"]))

    assert len(results) == 2
    cart = client.get("/api/cart", headers=headers).json()
    assert {item["dish_id"] for item in cart["items"]} == {"r1-veg", "r1-jain"}
    assert cart["total"] == 500


def test_concurrent_add_and_profile_restriction_serialize_without_deadlock(
    client: TestClient, cart_catalog: None,
) -> None:
    headers = _auth(client, diet="nonveg", allergens=[])
    user_id = _user_id(client, headers)
    barrier = Barrier(2)

    def add_meat() -> int:
        barrier.wait()
        try:
            services.add_to_cart(user_id, services.CartItemInput(dish_id="r1-meat", quantity=1))
            return 200
        except services.ServiceError as exc:
            return exc.status_code

    def restrict_diet() -> services.Profile:
        barrier.wait()
        return services.update_profile(user_id, services.ProfileUpdate(diet="veg"))

    with ThreadPoolExecutor(max_workers=2) as pool:
        add_future = pool.submit(add_meat)
        profile_future = pool.submit(restrict_diet)
        add_status = add_future.result()
        assert profile_future.result().diet == "veg"

    cart = client.get("/api/cart", headers=headers).json()
    assert add_status in (200, 400)
    if add_status == 400:
        assert cart["items"] == []
    else:
        assert [item["dish_id"] for item in cart["items"]] == ["r1-meat"]


def test_quantity_cap_accepts_50_and_rejects_51(client: TestClient, cart_catalog: None) -> None:
    headers = _auth(client, budget=100)
    at_cap = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-re", "quantity": 50})
    assert at_cap.status_code == 200
    assert at_cap.json()["items"][0]["quantity"] == 50
    over_cap = client.post("/api/cart/items", headers=headers, json={"dish_id": "r1-re", "quantity": 51})
    assert over_cap.status_code == 422
    assert client.get("/api/cart", headers=headers).json() == at_cap.json()


@pytest.mark.parametrize("bad_allergens", [
    ["  Peanuts "],
    ["peanuts"],
    ["Tree Nut"],
    ["EGGS"],
    ["milk"],
    [""],
    ["dairy", "milk"],
    [None],
])
def test_database_rejects_bad_allergens(
    client: TestClient, cart_catalog: None, auth_database: str, bad_allergens: list,
) -> None:
    headers = _auth(client, diet="nonveg", allergens=["dairy"])
    user_id = _user_id(client, headers)
    with pytest.raises(psycopg.errors.CheckViolation):
        with psycopg.connect(auth_database) as conn:
            conn.execute(
                "UPDATE users SET allergens = %s::text[] WHERE id = %s",
                (bad_allergens, user_id),
            )
    with pytest.raises(psycopg.errors.CheckViolation):
        with psycopg.connect(auth_database) as conn:
            conn.execute(
                "UPDATE dishes SET allergens = %s::text[] WHERE id = 'r1-veg'",
                (bad_allergens,),
            )
    with psycopg.connect(auth_database) as conn:
        assert conn.execute(
            "SELECT allergens FROM users WHERE id = %s", (user_id,),
        ).fetchone() == (["dairy"],)
        assert conn.execute(
            "SELECT allergens FROM dishes WHERE id = 'r1-veg'",
        ).fetchone() == ([],)


def test_diet_allows_rejects_unknown_diet() -> None:
    veg_dish = {"veg_type": "veg", "jain_friendly": True}
    meat_dish = {"veg_type": "nonveg", "jain_friendly": False}
    for unknown in ("vegan", "unknown", ""):
        assert services._diet_allows(unknown, veg_dish) is False
        assert services._diet_allows(unknown, meat_dish) is False
    assert services._diet_allows("nonveg", meat_dish) is True
