"""Exercise the auth contract against real Postgres, in disposable databases."""

import json
import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import jwt
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app import services
from app.main import app
from scripts.migrate import main as migrate

ROOT = Path(__file__).resolve().parents[1]
TEST_SECRET = "test-only-dummy-jwt-secret-at-least-32-bytes"
EVAL_INPUT = {"diet": "veg", "allergens": ["peanuts"], "city": "Mumbai", "budget": 500}
SIGNUP_INPUT = {
    "email": "person@example.com", "password": "long-enough-password",
    "address": "Flat 5, Example Road", "city": "Delhi", "diet": "jain",
    "allergens": ["dairy"], "default_budget": 700,
}


@pytest.fixture
def auth_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    source_url = os.environ["DATABASE_URL"]
    name = f"twiggy_auth_test_{uuid4().hex}"
    test_url = make_conninfo(source_url, dbname=name)
    with psycopg.connect(source_url, autocommit=True) as admin:
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            with psycopg.connect(test_url) as conn:
                conn.execute((ROOT / "db/schema.sql").read_text())
            monkeypatch.setenv("DATABASE_URL", test_url)
            monkeypatch.setenv("JWT_SECRET", TEST_SECRET)
            yield test_url
        finally:
            admin.execute(sql.SQL("DROP DATABASE {}").format(sql.Identifier(name)))


@pytest.fixture
def client(auth_database: str) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def eval_token(client: TestClient, **changes: object) -> str:
    response = client.post("/api/eval/token", json=EVAL_INPUT | changes)
    assert response.status_code == 200
    assert set(response.json()) == {"token"}
    return response.json()["token"]


def test_eval_contract_creates_fresh_users_without_login(client: TestClient, auth_database: str) -> None:
    first, second = eval_token(client), eval_token(client)
    profiles = [client.get("/api/profile", headers=bearer(token)).json() for token in (first, second)]
    assert first != second
    assert profiles[0]["id"] != profiles[1]["id"]
    for token, profile in zip((first, second), profiles):
        claims = jwt.decode(token, TEST_SECRET, algorithms=["HS256"])
        assert claims["sub"] == profile["id"]
        assert claims["exp"] - claims["iat"] == 24 * 60 * 60
        assert profile == {
            "id": profile["id"], "address": "", "city": "Mumbai", "diet": "veg",
            "allergens": ["peanut"], "default_budget": 500,
            "address_lat": 19.0760, "address_lng": 72.8777,
        }
    with psycopg.connect(auth_database) as conn:
        rows = conn.execute("SELECT email, password_hash, is_eval_user FROM users").fetchall()
    assert rows == [(None, None, True), (None, None, True)]


@pytest.mark.parametrize("diet", ["veg", "jain", "eggetarian", "nonveg"])
def test_all_diets_round_trip(client: TestClient, diet: str) -> None:
    token = eval_token(client, diet=diet)
    assert client.get("/api/profile", headers=bearer(token)).json()["diet"] == diet


def test_city_centres_exactly_cover_dataset(client: TestClient) -> None:
    cities = {row["city"] for row in json.loads((ROOT / "data/restaurants.json").read_text())}
    assert set(services.CITY_CENTRES) == cities
    for city, centre in services.CITY_CENTRES.items():
        token = eval_token(client, city=city)
        profile = client.get("/api/profile", headers=bearer(token)).json()
        assert (profile["address_lat"], profile["address_lng"]) == centre


def test_signup_hashes_password_and_login(client: TestClient, auth_database: str) -> None:
    response = client.post("/api/signup", json=SIGNUP_INPUT)
    assert response.status_code == 201
    token = response.json()["token"]
    profile = client.get("/api/profile", headers=bearer(token)).json()
    assert {name: profile[name] for name in ("address", "city", "diet", "allergens", "default_budget")} == {
        name: SIGNUP_INPUT[name] for name in ("address", "city", "diet", "allergens", "default_budget")
    }
    with psycopg.connect(auth_database) as conn:
        password_hash = conn.execute("SELECT password_hash FROM users WHERE id = %s", (profile["id"],)).fetchone()[0]
    assert password_hash != SIGNUP_INPUT["password"]
    assert password_hash.startswith("$argon2id$")
    assert services.PASSWORD_HASH.verify(SIGNUP_INPUT["password"], password_hash)
    assert "password" not in response.text and "password" not in str(profile)
    login = client.post("/api/login", json={"email": "PERSON@example.com", "password": SIGNUP_INPUT["password"]})
    assert login.status_code == 200
    assert client.get("/api/profile", headers=bearer(login.json()["token"])).json() == profile
    duplicate = client.post("/api/signup", json=SIGNUP_INPUT | {"email": "PERSON@example.com"})
    assert duplicate.status_code == 409


def test_wrong_password_and_unknown_email(client: TestClient) -> None:
    assert client.post("/api/signup", json=SIGNUP_INPUT).status_code == 201
    for credentials in (
        {"email": SIGNUP_INPUT["email"], "password": "wrong-password"},
        {"email": "unknown@example.com", "password": "wrong-password"},
    ):
        response = client.post("/api/login", json=credentials)
        assert response.status_code == 401
        assert response.json() == {"detail": "Invalid email or password"}


def test_profile_update_and_user_isolation(client: TestClient) -> None:
    first, second = eval_token(client), eval_token(client, city="Delhi", diet="jain")
    first_headers, second_headers = bearer(first), bearer(second)
    original_second = client.get("/api/profile", headers=second_headers).json()
    other_id = original_second["id"]
    # No route or body field can select another user's profile.
    assert client.get(f"/api/profile/{other_id}", headers=first_headers).status_code == 404
    assert client.patch(f"/api/profile/{other_id}", headers=first_headers, json={"diet": "nonveg"}).status_code == 404
    response = client.get("/api/profile", headers=first_headers, params={"user_id": other_id})
    assert response.status_code == 200
    assert response.json()["id"] != other_id
    for key in ("id", "user_id"):
        response = client.patch("/api/profile", headers=first_headers, json={key: other_id, "diet": "nonveg"})
        assert response.status_code == 422
    changes = {"address": "New flat", "city": "Pune", "diet": "eggetarian", "allergens": ["soy"], "default_budget": 900}
    response = client.patch("/api/profile", headers=first_headers, params={"user_id": other_id}, json=changes)
    assert response.status_code == 200
    updated = response.json()
    assert {key: updated[key] for key in changes} == changes
    assert (updated["address_lat"], updated["address_lng"]) == services.CITY_CENTRES["Pune"]
    assert client.get("/api/profile", headers=second_headers).json() == original_second
    assert client.get("/api/profile", headers=first_headers).json() == updated
    # Partial edits preserve omitted fields; nullable budget can be cleared.
    cleared = client.patch("/api/profile", headers=first_headers, json={"default_budget": None}).json()
    assert cleared == updated | {"default_budget": None}
    cleared = client.patch("/api/profile", headers=first_headers, json={"allergens": []}).json()
    assert cleared == updated | {"default_budget": None, "allergens": []}


def test_expired_tampered_and_missing_claims_rejected(client: TestClient) -> None:
    token = eval_token(client)
    claims = jwt.decode(token, TEST_SECRET, algorithms=["HS256"])
    expired = jwt.encode(claims | {"exp": datetime.now(timezone.utc) - timedelta(seconds=1)}, TEST_SECRET, algorithm="HS256")
    header, payload, signature = token.split(".")
    tampered = ".".join((header, payload, ("A" if signature[0] != "A" else "B") + signature[1:]))
    missing_exp = jwt.encode({"sub": claims["sub"], "iat": claims["iat"]}, TEST_SECRET, algorithm="HS256")
    unknown_user = jwt.encode(claims | {"sub": str(uuid4())}, TEST_SECRET, algorithm="HS256")
    malformed_id = jwt.encode(claims | {"sub": "not-a-uuid"}, TEST_SECRET, algorithm="HS256")
    for invalid in (expired, tampered, missing_exp, unknown_user, malformed_id, "not-a-token"):
        for method, kwargs in ((client.get, {}), (client.patch, {"json": {"diet": "nonveg"}})):
            response = method("/api/profile", headers=bearer(invalid), **kwargs)
            assert response.status_code == 401
            assert response.headers["www-authenticate"] == "Bearer"
    assert client.get("/api/profile", headers=bearer(token)).json()["diet"] == "veg"


def test_profile_requires_bearer_token(client: TestClient) -> None:
    for headers in ({}, {"Authorization": "Basic invalid"}):
        assert client.get("/api/profile", headers=headers).status_code == 401
        assert client.patch("/api/profile", headers=headers, json={"diet": "veg"}).status_code == 401


@pytest.mark.parametrize("changes", [
    {"diet": "vegan"}, {"city": "London"}, {"budget": -1}, {"budget": 1.5},
    {"budget": True}, {"budget": 2_147_483_648}, {"allergens": "peanuts"}, {"allergens": [""]},
    {"allergens": ["milk"]}, {"allergens": ["   "]}, {"allergens": ["nuts"]},
    {"user_id": str(uuid4())}, {"address_lat": 1.0},
])
def test_invalid_eval_input_does_not_create_user(client: TestClient, auth_database: str, changes: dict) -> None:
    response = client.post("/api/eval/token", json=EVAL_INPUT | changes)
    assert response.status_code == 422
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0


@pytest.mark.parametrize("changes", [
    {"city": "London"}, {"city": None}, {"diet": "vegan"}, {"diet": None},
    {"default_budget": -1}, {"default_budget": True}, {"default_budget": 2_147_483_648}, {"allergens": None},
    {"allergens": [""]}, {"allergens": ["milk"]}, {"allergens": ["   "]},
    {"address": None}, {"address_lat": 0},
])
def test_invalid_profile_edits_are_atomic(client: TestClient, changes: dict) -> None:
    headers = bearer(eval_token(client))
    original = client.get("/api/profile", headers=headers).json()
    response = client.patch("/api/profile", headers=headers, json=changes)
    assert response.status_code == 422
    assert client.get("/api/profile", headers=headers).json() == original


def test_missing_secret_never_creates_user(client: TestClient, auth_database: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JWT_SECRET")
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        client.post("/api/eval/token", json=EVAL_INPUT)
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        client.post("/api/signup", json=SIGNUP_INPUT)
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0


def test_existing_database_address_migration_preserves_users(client: TestClient, auth_database: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = eval_token(client)
    original = client.get("/api/profile", headers=bearer(token)).json()
    with psycopg.connect(auth_database) as conn:
        conn.execute("ALTER TABLE users DROP COLUMN address")
    monkeypatch.chdir(tmp_path)
    migrate()
    migrate()
    assert client.get("/api/profile", headers=bearer(token)).json() == original
    assert client.patch("/api/profile", headers=bearer(token), json={"address": "Migrated address"}).json()["address"] == "Migrated address"
    assert eval_token(client) != token


def test_signup_budget_overflow_does_not_create_user(client: TestClient, auth_database: str) -> None:
    response = client.post("/api/signup", json=SIGNUP_INPUT | {"default_budget": 2_147_483_648})
    assert response.status_code == 422
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM users").fetchone()[0] == 0


@pytest.mark.parametrize("budget", [0, 2001, 2_147_483_647])
def test_supported_budget_boundaries_round_trip(client: TestClient, budget: int) -> None:
    token = eval_token(client, budget=budget)
    assert client.get("/api/profile", headers=bearer(token)).json()["default_budget"] == budget
    signup = client.post("/api/signup", json=SIGNUP_INPUT | {"default_budget": budget})
    assert signup.status_code == 201
    headers = bearer(signup.json()["token"])
    assert client.get("/api/profile", headers=headers).json()["default_budget"] == budget
    # Change from a different value to ensure the update actually stores the boundary.
    assert client.patch("/api/profile", headers=headers, json={"default_budget": 1}).status_code == 200
    updated = client.patch("/api/profile", headers=headers, json={"default_budget": budget})
    assert updated.status_code == 200
    assert updated.json()["default_budget"] == budget
    assert client.get("/api/profile", headers=headers).json()["default_budget"] == budget


def test_allergen_normalization_across_auth_endpoints(client: TestClient, auth_database: str) -> None:
    raw = ["  Peanuts ", "tree nut", "Tree Nuts", "EGGS", "DAIRY", "peanuts"]
    expected = ["peanut", "tree_nut", "egg", "dairy"]

    eval_headers = bearer(eval_token(client, allergens=raw))
    assert client.get("/api/profile", headers=eval_headers).json()["allergens"] == expected

    signup = client.post("/api/signup", json=SIGNUP_INPUT | {"allergens": raw})
    assert signup.status_code == 201
    signup_headers = bearer(signup.json()["token"])
    assert client.get("/api/profile", headers=signup_headers).json()["allergens"] == expected

    updated = client.patch("/api/profile", headers=signup_headers, json={"allergens": ["  Eggs ", "Tree Nut"]})
    assert updated.status_code == 200
    assert updated.json()["allergens"] == ["egg", "tree_nut"]

    bad_signup = client.post(
        "/api/signup",
        json=SIGNUP_INPUT | {"email": "bad@example.com", "allergens": ["milk"]},
    )
    assert bad_signup.status_code == 422
    with psycopg.connect(auth_database) as conn:
        assert conn.execute("SELECT count(*) FROM users WHERE email = 'bad@example.com'").fetchone()[0] == 0


def test_allergen_constraint_migration_is_idempotent_and_fails_on_bad_rows(
    client: TestClient, auth_database: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    token = eval_token(client)
    user_id = client.get("/api/profile", headers=bearer(token)).json()["id"]
    with psycopg.connect(auth_database) as conn:
        conn.execute("ALTER TABLE users DROP CONSTRAINT users_allergens_check")
        conn.execute("ALTER TABLE dishes DROP CONSTRAINT dishes_allergens_check")
        conn.execute(
            "INSERT INTO restaurants VALUES ('r1','r1','Mumbai','Indian','desc',19.076,72.8777,4.5,'all day',true,2)"
        )
        conn.execute(
            "INSERT INTO dishes VALUES ('d1','r1','dish','veg',true,0,%s,100,10,4.5)",
            (["dairy"],),
        )
    monkeypatch.chdir(tmp_path)
    migrate()
    migrate()
    with pytest.raises(psycopg.errors.CheckViolation):
        with psycopg.connect(auth_database) as conn:
            conn.execute("UPDATE users SET allergens = %s WHERE id = %s", (["milk"], user_id))
    with pytest.raises(psycopg.errors.CheckViolation):
        with psycopg.connect(auth_database) as conn:
            conn.execute("UPDATE dishes SET allergens = %s WHERE id = 'd1'", (["milk"],))

    for table, key_col, key_val, bad in (
        ("users", "id", user_id, ["peanuts"]),
        ("dishes", "id", "d1", ["EGGS"]),
    ):
        with psycopg.connect(auth_database) as conn:
            conn.execute(f"ALTER TABLE {table} DROP CONSTRAINT {table}_allergens_check")
            conn.execute(f"UPDATE {table} SET allergens = %s WHERE {key_col} = %s", (bad, key_val))
        with pytest.raises(psycopg.errors.CheckViolation):
            migrate()
        with psycopg.connect(auth_database) as conn:
            assert conn.execute(
                f"SELECT allergens FROM {table} WHERE {key_col} = %s", (key_val,),
            ).fetchone() == (bad,)
            conn.execute(f"UPDATE {table} SET allergens = %s WHERE {key_col} = %s", ([], key_val))
        migrate()
