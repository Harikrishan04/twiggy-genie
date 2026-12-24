"""Authentication and profile rules shared by REST and future MCP callers."""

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
PASSWORD_HASH = PasswordHash.recommended()
TOKEN_LIFETIME = timedelta(hours=24)
PROFILE_COLUMNS = "id, address, city, address_lat, address_lng, diet, allergens, default_budget"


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


class ProfileUpdate(InputModel):
    address: str | None = Field(default=None, max_length=2000)
    city: str | None = None
    diet: Diet | None = None
    allergens: list[Allergen] | None = Field(default=None, max_length=100)
    default_budget: Budget | None = None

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
        profile = ProfileFields(**values)
        latitude, longitude = CITY_CENTRES[profile.city]
        updated = conn.execute(
            f"""UPDATE users SET address = %s, city = %s, address_lat = %s,
                address_lng = %s, diet = %s, allergens = %s, default_budget = %s
                WHERE id = %s RETURNING {PROFILE_COLUMNS}""",
            (profile.address, profile.city, latitude, longitude, profile.diet,
             profile.allergens, profile.default_budget, user_id),
        ).fetchone()
    return Profile(**updated)
