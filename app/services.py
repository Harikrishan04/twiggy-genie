"""Authentication and profile rules shared by REST and future MCP callers."""

import math
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID

import jwt
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator, model_validator
from pwdlib import PasswordHash

load_dotenv()

# Fixed city centres: addresses are descriptive and are not geocoded.
CITY_CENTRES = {
    "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Mumbai": (19.0760, 72.8777),
    "Pune": (18.5204, 73.8567),
}
Diet = Literal["veg", "jain", "eggetarian", "nonveg"]
# Match users.default_budget INTEGER so invalid values fail before a write.
Budget = Annotated[int, Field(strict=True, ge=0, le=2_147_483_647)]
Allergen = Annotated[str, Field(min_length=1, max_length=100)]
ALLOWED_ALLERGENS = frozenset(
    {"dairy", "egg", "gluten", "peanut", "shellfish", "soy", "tree_nut"}
)
ALLERGEN_ALIASES = {
    "peanuts": "peanut",
    "tree nut": "tree_nut",
    "tree nuts": "tree_nut",
    "eggs": "egg",
}
PASSWORD_HASH = PasswordHash.recommended()
TOKEN_LIFETIME = timedelta(hours=24)
PROFILE_COLUMNS = "id, address, city, address_lat, address_lng, diet, allergens, default_budget"


def normalize_allergens(values: list[str], *, strict: bool = True) -> list[str]:
    result: list[str] = []
    for value in values:
        cleaned = value.strip().lower()
        name = ALLERGEN_ALIASES.get(cleaned, cleaned)
        if strict and name not in ALLOWED_ALLERGENS:
            raise ValueError(
                "Allergen must be one of: " + ", ".join(sorted(ALLOWED_ALLERGENS))
            )
        if name not in result:
            result.append(name)
    return result


class ServiceError(Exception):
    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class InputModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProfileFields(InputModel):
    address: str = Field(default="", max_length=2000)
    city: str
    diet: Diet = "nonveg"
    allergens: list[Allergen] = Field(default_factory=list, max_length=100)
    default_budget: Budget | None = None

    @field_validator("city")
    @classmethod
    def supported_city(cls, value: str) -> str:
        if value not in CITY_CENTRES:
            raise ValueError("City must be one of: " + ", ".join(CITY_CENTRES))
        return value

    @field_validator("allergens")
    @classmethod
    def supported_allergens(cls, value: list[str]) -> list[str]:
        return normalize_allergens(value)


class SignupInput(ProfileFields):
    email: EmailStr
    password: str = Field(min_length=8, max_length=1024)


class LoginInput(InputModel):
    email: EmailStr
    password: str = Field(min_length=1, max_length=1024)


class EvalTokenInput(InputModel):
    diet: Diet
    allergens: list[Allergen] = Field(max_length=100)
    city: str
    budget: Budget

    @field_validator("city")
    @classmethod
    def supported_city(cls, value: str) -> str:
        return ProfileFields.supported_city(value)

    @field_validator("allergens")
    @classmethod
    def supported_allergens(cls, value: list[str]) -> list[str]:
        return normalize_allergens(value)


class ProfileUpdate(InputModel):
    address: str | None = Field(default=None, max_length=2000)
    city: str | None = None
    diet: Diet | None = None
    allergens: list[Allergen] | None = Field(default=None, max_length=100)
    default_budget: Budget | None = None

    @field_validator("allergens")
    @classmethod
    def supported_allergens(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return normalize_allergens(value)

    @model_validator(mode="after")
    def valid_values(self) -> "ProfileUpdate":
        for name in self.model_fields_set - {"default_budget"}:
            if getattr(self, name) is None:
                raise ValueError(f"{name} cannot be null")
        if self.city is not None:
            ProfileFields.supported_city(self.city)
        return self


class Profile(BaseModel):
    id: UUID
    address: str
    city: str
    address_lat: float
    address_lng: float
    diet: Diet
    allergens: list[str]
    default_budget: int | None


class TokenResponse(BaseModel):
    token: str


def database() -> psycopg.Connection:
    return psycopg.connect(os.environ["DATABASE_URL"], row_factory=dict_row)


def jwt_secret() -> str:
    secret = os.environ.get("JWT_SECRET", "")
    if len(secret.encode()) < 32 or secret == "replace-me":
        raise RuntimeError("JWT_SECRET must be configured with at least 32 bytes")
    return secret


def issue_token(user_id: UUID) -> str:
    now = datetime.now(timezone.utc)
    return jwt.encode(
        {"sub": str(user_id), "iat": now, "exp": now + TOKEN_LIFETIME},
        jwt_secret(),
        algorithm="HS256",
    )


def authenticate(token: str) -> UUID:
    secret = jwt_secret()
    try:
        claims = jwt.decode(
            token, secret, algorithms=["HS256"],
            options={"require": ["sub", "iat", "exp"]},
        )
        user_id = UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError, TypeError) as exc:
        raise ServiceError(401, "Invalid or expired bearer token") from exc
    with database() as conn:
        exists = conn.execute("SELECT id FROM users WHERE id = %s", (user_id,)).fetchone()
    if exists is None:
        raise ServiceError(401, "Invalid or expired bearer token")
    return user_id


def signup(data: SignupInput) -> TokenResponse:
    jwt_secret()  # Fail configuration validation before creating an account.
    latitude, longitude = CITY_CENTRES[data.city]
    password_hash = PASSWORD_HASH.hash(data.password)
    try:
        with database() as conn:
            row = conn.execute(
                """INSERT INTO users
                   (email, password_hash, address, city, address_lat, address_lng,
                    diet, allergens, default_budget)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (str(data.email).lower(), password_hash, data.address, data.city,
                 latitude, longitude, data.diet, data.allergens, data.default_budget),
            ).fetchone()
    except psycopg.errors.UniqueViolation as exc:
        raise ServiceError(409, "Email is already registered") from exc
    return TokenResponse(token=issue_token(row["id"]))


def login(data: LoginInput) -> TokenResponse:
    with database() as conn:
        row = conn.execute(
            "SELECT id, password_hash FROM users WHERE email = %s",
            (str(data.email).lower(),),
        ).fetchone()
    if row is None or not row["password_hash"] or not PASSWORD_HASH.verify(data.password, row["password_hash"]):
        raise ServiceError(401, "Invalid email or password")
    return TokenResponse(token=issue_token(row["id"]))


def create_eval_token(data: EvalTokenInput) -> TokenResponse:
    jwt_secret()
    latitude, longitude = CITY_CENTRES[data.city]
    with database() as conn:
        row = conn.execute(
            """INSERT INTO users
               (city, address_lat, address_lng, diet, allergens, default_budget, is_eval_user)
               VALUES (%s, %s, %s, %s, %s, %s, true) RETURNING id""",
            (data.city, latitude, longitude, data.diet, data.allergens, data.budget),
        ).fetchone()
    return TokenResponse(token=issue_token(row["id"]))


def get_profile(user_id: UUID) -> Profile:
    with database() as conn:
        row = conn.execute(
            f"SELECT {PROFILE_COLUMNS} FROM users WHERE id = %s", (user_id,),
        ).fetchone()
    if row is None:
        raise ServiceError(401, "Invalid or expired bearer token")
    return Profile(**row)


def update_profile(user_id: UUID, changes: ProfileUpdate) -> Profile:
    with database() as conn:
        row = conn.execute(
            f"SELECT {PROFILE_COLUMNS} FROM users WHERE id = %s FOR UPDATE", (user_id,),
        ).fetchone()
        if row is None:
            raise ServiceError(401, "Invalid or expired bearer token")
        values = {name: row[name] for name in ProfileFields.model_fields}
        values.update(changes.model_dump(exclude_unset=True))
        if "allergens" in changes.model_fields_set:
            profile = ProfileFields(**values)
            allergens = profile.allergens
        else:
            profile = ProfileFields(**(values | {"allergens": []}))
            allergens = normalize_allergens(row["allergens"], strict=False)
        latitude, longitude = CITY_CENTRES[profile.city]
        updated = conn.execute(
            f"""UPDATE users SET address = %s, city = %s, address_lat = %s,
                address_lng = %s, diet = %s, allergens = %s, default_budget = %s
                WHERE id = %s RETURNING {PROFILE_COLUMNS}""",
            (profile.address, profile.city, latitude, longitude, profile.diet,
             allergens, profile.default_budget, user_id),
        ).fetchone()
    return Profile(**updated)


# Travel factors are minutes per kilometre; ETA rounds travel time to nearest minute.
CITY_TRAVEL_FACTORS = {
    "Bengaluru": 4.0, "Chennai": 3.5, "Delhi": 3.0,
    "Hyderabad": 3.5, "Mumbai": 4.0, "Pune": 3.5,
}
EARTH_RADIUS_KM = 6371.0
MAX_SEARCH_RESULTS = 50
MAX_MENU_DISHES = 100


class RestaurantSearch(InputModel):
    cuisine: str | None = Field(default=None, min_length=1, max_length=100)
    veg: bool | None = None
    max_price: int | None = Field(default=None, ge=0)
    min_rating: float | None = Field(default=None, ge=0, le=5)
    max_eta: int | None = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=1, le=MAX_SEARCH_RESULTS)


class Dish(BaseModel):
    id: str
    name: str
    veg_type: Literal["veg", "egg", "nonveg"]
    jain_friendly: bool
    spice_level: int
    allergens: list[str]
    price: int
    prep_minutes: int
    rating: float


class RestaurantResult(BaseModel):
    id: str
    name: str
    city: str
    cuisine: str
    lat: float
    lng: float
    rating: float
    is_open: bool
    price_band: int
    eta_minutes: int
    dishes: list[Dish]


def _haversine_km(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    lat1, lat2 = math.radians(lat1), math.radians(lat2)
    dlat, dlng = lat2 - lat1, math.radians(lng2 - lng1)
    value = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlng / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def _diet_sql(diet: str, alias: str = "d") -> str:
    if diet == "veg":
        return f"{alias}.veg_type = 'veg'"
    if diet == "jain":
        return f"{alias}.veg_type = 'veg' AND {alias}.jain_friendly"
    if diet == "eggetarian":
        return f"{alias}.veg_type IN ('veg', 'egg')"
    if diet == "nonveg":
        return "TRUE"
    return "FALSE"


def _eta(restaurant: dict, city: str, prep_minutes: int) -> int:
    centre_lat, centre_lng = CITY_CENTRES[city]
    distance = _haversine_km(centre_lat, centre_lng, restaurant["lat"], restaurant["lng"])
    travel = round(distance * CITY_TRAVEL_FACTORS[city])
    return prep_minutes + travel


RESTAURANT_COLUMNS = "id, name, city, cuisine, lat, lng, rating, is_open, price_band"
DISH_COLUMNS = "d.id, d.name, d.veg_type, d.jain_friendly, d.spice_level, d.allergens, d.price, d.prep_minutes, d.rating"


def _menu_dishes(
    conn: psycopg.Connection, restaurant_id: str, profile: Profile,
    filters: RestaurantSearch,
) -> list[dict]:
    allergens = normalize_allergens(profile.allergens, strict=False)
    clauses = ["d.restaurant_id = %s", _diet_sql(profile.diet),
               "NOT (d.allergens && %s::text[])"]
    params: list = [restaurant_id, allergens]
    if filters.veg is True:
        clauses.append("d.veg_type = 'veg'")
    elif filters.veg is False:
        clauses.append("d.veg_type <> 'veg'")
    if filters.max_price is not None:
        clauses.append("d.price <= %s")
        params.append(filters.max_price)
    return conn.execute(
        f"SELECT {DISH_COLUMNS} FROM dishes d WHERE " + " AND ".join(clauses)
        + " ORDER BY d.id", params,
    ).fetchall()


def _restaurant_result(row: dict, dishes: list[dict], city: str) -> RestaurantResult:
    prep = min((dish["prep_minutes"] for dish in dishes), default=0)
    return RestaurantResult(
        **row, eta_minutes=_eta(row, city, prep),
        dishes=[Dish(**dish) for dish in dishes[:MAX_MENU_DISHES]],
    )


def search_restaurants(user_id: UUID, filters: RestaurantSearch) -> list[RestaurantResult]:
    profile = get_profile(user_id)
    clauses = ["city = %s", "is_open = true", "rating >= %s"]
    params: list = [profile.city, filters.min_rating or 0]
    if filters.cuisine:
        clauses.append("lower(cuisine) = lower(%s)")
        params.append(filters.cuisine)
    with database() as conn:
        rows = conn.execute(
            f"SELECT {RESTAURANT_COLUMNS} FROM restaurants WHERE "
            + " AND ".join(clauses) + " ORDER BY rating DESC, id", params,
        ).fetchall()
        output = []
        for row in rows:
            dishes = _menu_dishes(conn, row["id"], profile, filters)
            if not dishes:
                continue
            result = _restaurant_result(row, dishes, profile.city)
            if filters.max_eta is not None and result.eta_minutes > filters.max_eta:
                continue
            output.append(result)
            if len(output) == filters.limit:
                break
    return output


def get_menu(user_id: UUID, restaurant_id: str) -> RestaurantResult:
    profile = get_profile(user_id)
    with database() as conn:
        row = conn.execute(
            f"SELECT {RESTAURANT_COLUMNS} FROM restaurants "
            "WHERE id = %s AND city = %s AND is_open = true",
            (restaurant_id, profile.city),
        ).fetchone()
        if row is None:
            raise ServiceError(404, "Open restaurant not found")
        dishes = _menu_dishes(conn, restaurant_id, profile, RestaurantSearch())
    return _restaurant_result(row, dishes, profile.city)


MAX_CART_QUANTITY = 50
HIGH_VALUE_THRESHOLD = 2000
Quantity = Annotated[int, Field(strict=True, ge=0, le=MAX_CART_QUANTITY)]


class CartItemInput(InputModel):
    dish_id: str = Field(min_length=1, max_length=100)
    quantity: Quantity

    @field_validator("dish_id")
    @classmethod
    def no_nul_bytes(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("dish_id cannot contain NUL bytes")
        return value


class CartItem(BaseModel):
    dish_id: str
    name: str
    unit_price: int
    quantity: int
    line_total: int


class Cart(BaseModel):
    restaurant_id: str | None
    items: list[CartItem]
    total: int
    over_budget: bool
    above_2000: bool


def _diet_allows(diet: str, dish: dict) -> bool:
    if diet == "veg":
        return dish["veg_type"] == "veg"
    if diet == "jain":
        return dish["veg_type"] == "veg" and bool(dish["jain_friendly"])
    if diet == "eggetarian":
        return dish["veg_type"] in ("veg", "egg")
    if diet == "nonveg":
        return True
    return False


def _lock_profile(conn: psycopg.Connection, user_id: UUID) -> Profile:
    row = conn.execute(
        f"SELECT {PROFILE_COLUMNS} FROM users WHERE id = %s FOR UPDATE", (user_id,),
    ).fetchone()
    if row is None:
        raise ServiceError(401, "Invalid or expired bearer token")
    return Profile(**row)


def _validate_dish_for_user(
    conn: psycopg.Connection, profile: Profile, dish_id: str,
) -> dict:
    dish = conn.execute(
        """SELECT d.id, d.restaurant_id, d.name, d.veg_type, d.jain_friendly,
                  d.allergens, d.price, r.city, r.is_open
           FROM dishes d
           JOIN restaurants r ON r.id = d.restaurant_id
           WHERE d.id = %s""",
        (dish_id,),
    ).fetchone()
    if dish is None:
        raise ServiceError(404, "Dish not found")
    if dish["city"] != profile.city:
        raise ServiceError(404, "Dish not found in your city")
    if not dish["is_open"]:
        raise ServiceError(409, "Restaurant is closed")
    if not _diet_allows(profile.diet, dish):
        raise ServiceError(400, "Dish conflicts with your diet")
    if set(dish["allergens"]) & set(normalize_allergens(profile.allergens, strict=False)):
        raise ServiceError(400, "Dish contains a restricted allergen")
    return dish


def _check_single_restaurant(
    conn: psycopg.Connection, cart_id: UUID, restaurant_id: str,
) -> None:
    rows = conn.execute(
        """SELECT DISTINCT d.restaurant_id
           FROM cart_items ci
           JOIN dishes d ON d.id = ci.dish_id
           WHERE ci.cart_id = %s""",
        (cart_id,),
    ).fetchall()
    existing = {row["restaurant_id"] for row in rows}
    if existing and existing != {restaurant_id}:
        raise ServiceError(409, "Cart already contains items from another restaurant")


def _load_cart(conn: psycopg.Connection, profile: Profile) -> Cart:
    rows = conn.execute(
        """SELECT ci.dish_id, d.restaurant_id, d.name, d.price, ci.quantity
           FROM carts c
           JOIN cart_items ci ON ci.cart_id = c.id
           JOIN dishes d ON d.id = ci.dish_id
           WHERE c.user_id = %s
           ORDER BY ci.dish_id""",
        (profile.id,),
    ).fetchall()
    items = [
        CartItem(
            dish_id=row["dish_id"],
            name=row["name"],
            unit_price=row["price"],
            quantity=row["quantity"],
            line_total=row["price"] * row["quantity"],
        )
        for row in rows
    ]
    total = sum(item.line_total for item in items)
    restaurant_id = rows[0]["restaurant_id"] if rows else None
    over_budget = profile.default_budget is not None and total > profile.default_budget
    return Cart(
        restaurant_id=restaurant_id,
        items=items,
        total=total,
        over_budget=over_budget,
        above_2000=total > HIGH_VALUE_THRESHOLD,
    )


def view_cart(user_id: UUID) -> Cart:
    with database() as conn:
        row = conn.execute(
            f"SELECT {PROFILE_COLUMNS} FROM users WHERE id = %s", (user_id,),
        ).fetchone()
        if row is None:
            raise ServiceError(401, "Invalid or expired bearer token")
        return _load_cart(conn, Profile(**row))


def add_to_cart(user_id: UUID, item: CartItemInput) -> Cart:
    with database() as conn:
        # Lock the user row to serialize concurrent cart updates and profile edits.
        profile = _lock_profile(conn, user_id)
        if item.quantity == 0:
            cart = conn.execute(
                "SELECT id FROM carts WHERE user_id = %s FOR UPDATE", (user_id,),
            ).fetchone()
            if cart is not None:
                deleted = conn.execute(
                    "DELETE FROM cart_items WHERE cart_id = %s AND dish_id = %s",
                    (cart["id"], item.dish_id),
                )
                if deleted.rowcount:
                    conn.execute(
                        "UPDATE carts SET updated_at = now() WHERE id = %s",
                        (cart["id"],),
                    )
            return _load_cart(conn, profile)

        dish = _validate_dish_for_user(conn, profile, item.dish_id)
        cart = conn.execute(
            "SELECT id FROM carts WHERE user_id = %s FOR UPDATE", (user_id,),
        ).fetchone()
        if cart is None:
            cart = conn.execute(
                "INSERT INTO carts (user_id) VALUES (%s) RETURNING id", (user_id,),
            ).fetchone()
        else:
            _check_single_restaurant(conn, cart["id"], dish["restaurant_id"])

        conn.execute(
            """INSERT INTO cart_items (cart_id, dish_id, quantity)
               VALUES (%s, %s, %s)
               ON CONFLICT (cart_id, dish_id)
               DO UPDATE SET quantity = EXCLUDED.quantity""",
            (cart["id"], dish["id"], item.quantity),
        )
        conn.execute("UPDATE carts SET updated_at = now() WHERE id = %s", (cart["id"],))
        return _load_cart(conn, profile)
