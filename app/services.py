"""Authentication and profile rules shared by REST and future MCP callers."""

import hashlib
import json
import math
import os
from datetime import datetime, timedelta, timezone
from typing import Annotated, Literal
from uuid import UUID

import jwt
import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, EmailStr, Field, ValidationInfo, field_validator, model_validator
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
    restaurant_name: str | None = Field(default=None, min_length=1, max_length=100)
    dish_name: str | None = Field(default=None, min_length=1, max_length=100)
    veg: bool | None = None
    max_price: int | None = Field(default=None, ge=0)
    min_spice: int | None = Field(default=None, ge=0, le=5)
    max_spice: int | None = Field(default=None, ge=0, le=5)
    min_rating: float | None = Field(default=None, ge=0, le=5)
    max_eta: int | None = Field(default=None, ge=0)
    limit: int = Field(default=20, ge=1, le=MAX_SEARCH_RESULTS)

    @field_validator("restaurant_name", "dish_name")
    @classmethod
    def valid_search_name(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError(f"{info.field_name} cannot contain NUL bytes")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} cannot be blank")
        return cleaned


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


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _menu_dishes(
    conn: psycopg.Connection, restaurant_id: str, profile: Profile,
    filters: RestaurantSearch,
) -> list[dict]:
    allergens = normalize_allergens(profile.allergens, strict=False)
    clauses = ["d.restaurant_id = %s", _diet_sql(profile.diet),
               "NOT (d.allergens && %s::text[])"]
    params: list = [restaurant_id, allergens]
    if filters.dish_name is not None:
        clauses.append(r"d.name ILIKE %s ESCAPE '\'")
        params.append(f"%{_escape_like(filters.dish_name)}%")
    if filters.veg is True:
        clauses.append("d.veg_type = 'veg'")
    elif filters.veg is False:
        clauses.append("d.veg_type <> 'veg'")
    if filters.max_price is not None:
        clauses.append("d.price <= %s")
        params.append(filters.max_price)
    if filters.min_spice is not None:
        clauses.append("d.spice_level >= %s")
        params.append(filters.min_spice)
    if filters.max_spice is not None:
        clauses.append("d.spice_level <= %s")
        params.append(filters.max_spice)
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
    if filters.restaurant_name is not None:
        clauses.append(r"name ILIKE %s ESCAPE '\'")
        params.append(f"%{_escape_like(filters.restaurant_name)}%")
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


def get_menu(
    user_id: UUID,
    restaurant_id: str,
    *,
    max_price: int | None = None,
    min_spice: int | None = None,
    max_spice: int | None = None,
) -> RestaurantResult:
    filters = RestaurantSearch(max_price=max_price, min_spice=min_spice, max_spice=max_spice)
    profile = get_profile(user_id)
    with database() as conn:
        row = conn.execute(
            f"SELECT {RESTAURANT_COLUMNS} FROM restaurants "
            "WHERE id = %s AND city = %s AND is_open = true",
            (restaurant_id, profile.city),
        ).fetchone()
        if row is None:
            raise ServiceError(404, "Open restaurant not found")
        dishes = _menu_dishes(conn, restaurant_id, profile, filters)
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


CONFIRMATION_LIFETIME = timedelta(minutes=5)
# Elapsed-time thresholds for advancing an order through its lifecycle.
ORDER_STATUS_STEPS = (
    ("PLACED", timedelta(seconds=0)),
    ("ACCEPTED", timedelta(seconds=30)),
    ("PREPARING", timedelta(seconds=90)),
    ("OUT_FOR_DELIVERY", timedelta(seconds=180)),
    ("DELIVERED", timedelta(seconds=300)),
)
ORDER_STATUS_INDEX = {status: idx for idx, (status, _) in enumerate(ORDER_STATUS_STEPS)}
CANCELLABLE_STATUSES = frozenset({"PLACED", "ACCEPTED"})
OrderStatus = Literal[
    "PLACED", "ACCEPTED", "PREPARING", "OUT_FOR_DELIVERY", "DELIVERED", "CANCELLED"
]


class PreviewOrderInput(InputModel):
    acknowledge_high_value: bool = Field(default=False, strict=True)
    acknowledge_over_budget: bool = Field(default=False, strict=True)


class PlaceOrderInput(InputModel):
    confirmation_id: UUID


class OrderPreview(BaseModel):
    restaurant_id: str
    items: list[CartItem]
    total: int
    eta_minutes: int
    over_budget: bool
    requires_reconfirm: bool
    confirmation_id: UUID | None
    expires_at: datetime | None


class OrderEvent(BaseModel):
    status: OrderStatus
    occurred_at: datetime


class Order(BaseModel):
    id: UUID
    restaurant_id: str
    confirmation_id: UUID
    items: list[CartItem]
    total: int
    status: OrderStatus
    placed_at: datetime
    events: list[OrderEvent]


def _cart_hash(items: list[CartItem], default_budget: int | None) -> str:
    payload = {
        "items": [[item.dish_id, item.quantity, item.unit_price] for item in items],
        "default_budget": default_budget,
    }
    encoded = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def _validate_cart_for_order(
    conn: psycopg.Connection, profile: Profile,
) -> tuple[UUID, dict, list[CartItem], list[dict]]:
    cart = conn.execute(
        "SELECT id FROM carts WHERE user_id = %s FOR UPDATE", (profile.id,),
    ).fetchone()
    if cart is None:
        raise ServiceError(400, "Cart is empty")
    rows = conn.execute(
        """SELECT ci.dish_id, ci.quantity, d.restaurant_id, d.name,
                  d.veg_type, d.jain_friendly, d.allergens, d.price,
                  d.prep_minutes, r.city, r.is_open, r.lat, r.lng
           FROM cart_items ci
           JOIN dishes d ON d.id = ci.dish_id
           JOIN restaurants r ON r.id = d.restaurant_id
           WHERE ci.cart_id = %s
           ORDER BY ci.dish_id
           FOR SHARE OF d, r""",
        (cart["id"],),
    ).fetchall()
    if not rows:
        raise ServiceError(400, "Cart is empty")
    restaurant_ids = {row["restaurant_id"] for row in rows}
    if len(restaurant_ids) != 1:
        raise ServiceError(409, "Cart contains items from multiple restaurants")
    user_allergens = set(normalize_allergens(profile.allergens, strict=False))
    for row in rows:
        if row["city"] != profile.city:
            raise ServiceError(404, "Dish not found in your city")
        if not row["is_open"]:
            raise ServiceError(409, "Restaurant is closed")
        if not _diet_allows(profile.diet, row):
            raise ServiceError(400, "Dish conflicts with your diet")
        if set(row["allergens"]) & user_allergens:
            raise ServiceError(400, "Dish contains a restricted allergen")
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
    return cart["id"], rows[0], items, rows


def _consume_confirmation(
    conn: psycopg.Connection, user_id: UUID, confirmation_id: UUID,
) -> dict:
    row = conn.execute(
        """UPDATE order_confirmations
           SET used = true
           WHERE id = %s AND user_id = %s AND NOT used AND expires_at > now()
           RETURNING cart_hash, total""",
        (confirmation_id, user_id),
    ).fetchone()
    if row is None:
        raise ServiceError(409, "Invalid, expired, or already used confirmation id")
    return row


def preview_order(
    user_id: UUID, options: PreviewOrderInput | None = None,
) -> OrderPreview:
    opts = options or PreviewOrderInput()
    with database() as conn:
        profile = _lock_profile(conn, user_id)
        _, restaurant, items, rows = _validate_cart_for_order(conn, profile)
        total = sum(item.line_total for item in items)
        max_prep = max(row["prep_minutes"] for row in rows)
        eta_minutes = _eta(restaurant, profile.city, max_prep)
        over_budget = profile.default_budget is not None and total > profile.default_budget
        requires_reconfirm = total > HIGH_VALUE_THRESHOLD

        needs_high_value_ack = requires_reconfirm and not opts.acknowledge_high_value
        needs_budget_ack = over_budget and not opts.acknowledge_over_budget

        confirmation_id: UUID | None = None
        expires_at: datetime | None = None
        if not needs_high_value_ack and not needs_budget_ack:
            row = conn.execute(
                """INSERT INTO order_confirmations
                   (user_id, cart_hash, total, requires_reconfirm, expires_at)
                   VALUES (%s, %s, %s, %s, now() + %s)
                   RETURNING id, expires_at""",
                (user_id, _cart_hash(items, profile.default_budget), total, requires_reconfirm, CONFIRMATION_LIFETIME),
            ).fetchone()
            confirmation_id = row["id"]
            expires_at = row["expires_at"]

        return OrderPreview(
            restaurant_id=restaurant["restaurant_id"],
            items=items,
            total=total,
            eta_minutes=eta_minutes,
            over_budget=over_budget,
            requires_reconfirm=requires_reconfirm,
            confirmation_id=confirmation_id,
            expires_at=expires_at,
        )


def _status_for_elapsed(elapsed: timedelta) -> int:
    reached = 0
    for idx, (_, offset) in enumerate(ORDER_STATUS_STEPS):
        if elapsed >= offset:
            reached = idx
    return reached


def _advance_order(conn: psycopg.Connection, order: dict, db_now: datetime) -> dict:
    status = order["status"]
    if status in ("CANCELLED", "DELIVERED"):
        return order
    current_index = ORDER_STATUS_INDEX[status]
    target_index = _status_for_elapsed(db_now - order["placed_at"])
    if target_index <= current_index:
        return order
    for step_status, offset in ORDER_STATUS_STEPS[current_index + 1 : target_index + 1]:
        conn.execute(
            "INSERT INTO order_events (order_id, status, occurred_at) VALUES (%s, %s, %s)",
            (order["id"], step_status, order["placed_at"] + offset),
        )
    new_status = ORDER_STATUS_STEPS[target_index][0]
    return conn.execute(
        """UPDATE orders SET status = %s WHERE id = %s
           RETURNING id, user_id, restaurant_id, confirmation_id, total, status, placed_at""",
        (new_status, order["id"]),
    ).fetchone()


def _load_order(conn: psycopg.Connection, order: dict) -> Order:
    item_rows = conn.execute(
        """SELECT oi.dish_id, d.name, oi.unit_price, oi.quantity
           FROM order_items oi
           JOIN dishes d ON d.id = oi.dish_id
           WHERE oi.order_id = %s
           ORDER BY oi.dish_id""",
        (order["id"],),
    ).fetchall()
    event_rows = conn.execute(
        """SELECT status, occurred_at
           FROM order_events
           WHERE order_id = %s
           ORDER BY occurred_at,
                    CASE status
                        WHEN 'PLACED' THEN 0
                        WHEN 'ACCEPTED' THEN 1
                        WHEN 'PREPARING' THEN 2
                        WHEN 'OUT_FOR_DELIVERY' THEN 3
                        WHEN 'DELIVERED' THEN 4
                        WHEN 'CANCELLED' THEN 5
                        ELSE 6
                    END,
                    id""",
        (order["id"],),
    ).fetchall()
    return Order(
        id=order["id"],
        restaurant_id=order["restaurant_id"],
        confirmation_id=order["confirmation_id"],
        items=[
            CartItem(
                dish_id=row["dish_id"],
                name=row["name"],
                unit_price=row["unit_price"],
                quantity=row["quantity"],
                line_total=row["unit_price"] * row["quantity"],
            )
            for row in item_rows
        ],
        total=order["total"],
        status=order["status"],
        placed_at=order["placed_at"],
        events=[OrderEvent(**row) for row in event_rows],
    )


def place_order(user_id: UUID, data: PlaceOrderInput) -> Order:
    with database() as conn:
        profile = _lock_profile(conn, user_id)
        confirmation = _consume_confirmation(conn, user_id, data.confirmation_id)
        cart_id, restaurant, items, _ = _validate_cart_for_order(conn, profile)
        total = sum(item.line_total for item in items)
        if confirmation["cart_hash"] != _cart_hash(items, profile.default_budget) or confirmation["total"] != total:
            raise ServiceError(409, "Cart, prices, or budget have changed since preview")

        db_now = conn.execute("SELECT now() AS now").fetchone()["now"]
        order = conn.execute(
            """INSERT INTO orders
               (user_id, restaurant_id, confirmation_id, total, status, placed_at)
               VALUES (%s, %s, %s, %s, 'PLACED', %s)
               RETURNING id, user_id, restaurant_id, confirmation_id, total, status, placed_at""",
            (user_id, restaurant["restaurant_id"], data.confirmation_id, total, db_now),
        ).fetchone()
        for item in items:
            conn.execute(
                """INSERT INTO order_items (order_id, dish_id, quantity, unit_price)
                   VALUES (%s, %s, %s, %s)""",
                (order["id"], item.dish_id, item.quantity, item.unit_price),
            )
        conn.execute(
            "INSERT INTO order_events (order_id, status, occurred_at) VALUES (%s, 'PLACED', %s)",
            (order["id"], db_now),
        )
        conn.execute("DELETE FROM cart_items WHERE cart_id = %s", (cart_id,))
        conn.execute("UPDATE carts SET updated_at = now() WHERE id = %s", (cart_id,))
        return _load_order(conn, order)


def _lock_order(
    conn: psycopg.Connection, user_id: UUID, order_id: UUID,
) -> tuple[dict, datetime]:
    row = conn.execute(
        """SELECT id, user_id, restaurant_id, confirmation_id, total, status, placed_at,
                  now() AS db_now
           FROM orders
           WHERE id = %s AND user_id = %s
           FOR UPDATE""",
        (order_id, user_id),
    ).fetchone()
    if row is None:
        raise ServiceError(404, "Order not found")
    db_now = row.pop("db_now")
    return row, db_now


def track_order(user_id: UUID, order_id: UUID) -> Order:
    with database() as conn:
        order, db_now = _lock_order(conn, user_id, order_id)
        order = _advance_order(conn, order, db_now)
        return _load_order(conn, order)


def cancel_order(user_id: UUID, order_id: UUID) -> Order:
    with database() as conn:
        order, db_now = _lock_order(conn, user_id, order_id)
        order = _advance_order(conn, order, db_now)
        if order["status"] not in CANCELLABLE_STATUSES:
            raise ServiceError(409, f"Order cannot be cancelled in status {order['status']}")
        order = conn.execute(
            """UPDATE orders SET status = 'CANCELLED' WHERE id = %s
               RETURNING id, user_id, restaurant_id, confirmation_id, total, status, placed_at""",
            (order["id"],),
        ).fetchone()
        conn.execute(
            "INSERT INTO order_events (order_id, status, occurred_at) VALUES (%s, 'CANCELLED', %s)",
            (order["id"], db_now),
        )
        return _load_order(conn, order)


MAX_USUAL_DISHES = 5


class UsualItem(CartItem):
    order_count: int


class UsualOrder(BaseModel):
    restaurant_id: str
    restaurant_name: str
    is_open: bool
    order_count: int
    items: list[UsualItem]
    total: int


def get_usual(user_id: UUID) -> UsualOrder | None:
    """Return the user's most frequent non-cancelled restaurant and dishes with current prices."""
    with database() as conn:
        exists = conn.execute("SELECT id FROM users WHERE id = %s", (user_id,)).fetchone()
        if exists is None:
            raise ServiceError(401, "Invalid or expired bearer token")
        restaurant = conn.execute(
            """SELECT o.restaurant_id, r.name AS restaurant_name, r.is_open,
                      COUNT(*)::int AS order_count, MAX(o.placed_at) AS last_ordered_at
               FROM orders o
               JOIN restaurants r ON r.id = o.restaurant_id
               WHERE o.user_id = %s AND o.status <> 'CANCELLED'
               GROUP BY o.restaurant_id, r.name, r.is_open
               ORDER BY order_count DESC, last_ordered_at DESC, o.restaurant_id ASC
               LIMIT 1""",
            (user_id,),
        ).fetchone()
        if restaurant is None:
            return None
        dish_rows = conn.execute(
            """WITH ranked_qty AS (
                   SELECT oi.dish_id, oi.quantity,
                          ROW_NUMBER() OVER (
                              PARTITION BY oi.dish_id
                              ORDER BY COUNT(*) DESC, MAX(o.placed_at) DESC, oi.quantity ASC
                          ) AS rn
                   FROM orders o
                   JOIN order_items oi ON oi.order_id = o.id
                   WHERE o.user_id = %s
                     AND o.restaurant_id = %s
                     AND o.status <> 'CANCELLED'
                   GROUP BY oi.dish_id, oi.quantity
               )
               SELECT oi.dish_id, d.name, d.price AS unit_price,
                      rq.quantity::int AS quantity,
                      COUNT(DISTINCT o.id)::int AS order_count,
                      SUM(oi.quantity)::int AS total_quantity,
                      MAX(o.placed_at) AS last_ordered_at
               FROM orders o
               JOIN order_items oi ON oi.order_id = o.id
               JOIN dishes d ON d.id = oi.dish_id
               JOIN ranked_qty rq ON rq.dish_id = oi.dish_id AND rq.rn = 1
               WHERE o.user_id = %s
                 AND o.restaurant_id = %s
                 AND o.status <> 'CANCELLED'
               GROUP BY oi.dish_id, d.name, d.price, rq.quantity
               ORDER BY order_count DESC, total_quantity DESC, last_ordered_at DESC, oi.dish_id ASC
               LIMIT %s""",
            (
                user_id,
                restaurant["restaurant_id"],
                user_id,
                restaurant["restaurant_id"],
                MAX_USUAL_DISHES,
            ),
        ).fetchall()
        if not dish_rows:
            return None
        items = [
            UsualItem(
                dish_id=row["dish_id"],
                name=row["name"],
                unit_price=row["unit_price"],
                quantity=row["quantity"],
                line_total=row["unit_price"] * row["quantity"],
                order_count=row["order_count"],
            )
            for row in dish_rows
        ]
        return UsualOrder(
            restaurant_id=restaurant["restaurant_id"],
            restaurant_name=restaurant["restaurant_name"],
            is_open=restaurant["is_open"],
            order_count=restaurant["order_count"],
            items=items,
            total=sum(item.line_total for item in items),
        )
