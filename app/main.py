"""FastAPI entry point. Business rules live in services."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.routing import Route

from app import services
from app.mcp_server import MCPMount, build_mcp_app

mcp_mount = MCPMount()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    mcp_server, mcp_asgi = build_mcp_app()
    mcp_mount.asgi = mcp_asgi
    app.state.mcp_server = mcp_server
    try:
        async with mcp_server.session_manager.run():
            yield
    finally:
        mcp_mount.asgi = None


app = FastAPI(title="Twiggy Genie", lifespan=lifespan)
app.router.routes.append(Route("/mcp", endpoint=mcp_mount, name="mcp", include_in_schema=False))
INDEX_PATH = Path(__file__).parent / "static" / "index.html"
bearer = HTTPBearer(auto_error=False)


@app.exception_handler(services.ServiceError)
async def service_error(request: Request, exc: services.ServiceError) -> JSONResponse:
    headers = {"WWW-Authenticate": "Bearer"} if exc.status_code == 401 else None
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code, headers=headers)


def current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> UUID:
    if credentials is None:
        raise services.ServiceError(401, "Bearer token required")
    return services.authenticate(credentials.credentials)


UserId = Annotated[UUID, Depends(current_user)]


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    return FileResponse(INDEX_PATH)


@app.post("/api/signup", response_model=services.TokenResponse, status_code=201)
def signup(data: services.SignupInput) -> services.TokenResponse:
    return services.signup(data)


@app.post("/api/login", response_model=services.TokenResponse)
def login(data: services.LoginInput) -> services.TokenResponse:
    return services.login(data)


@app.post("/api/eval/token", response_model=services.TokenResponse)
def eval_token(data: services.EvalTokenInput) -> services.TokenResponse:
    return services.create_eval_token(data)


@app.get("/api/profile", response_model=services.Profile)
def get_profile(user_id: UserId) -> services.Profile:
    return services.get_profile(user_id)


@app.patch("/api/profile", response_model=services.Profile)
def update_profile(data: services.ProfileUpdate, user_id: UserId) -> services.Profile:
    return services.update_profile(user_id, data)


@app.get("/api/restaurants", response_model=list[services.RestaurantResult])
def search_restaurants(
    filters: Annotated[services.RestaurantSearch, Depends()], user_id: UserId,
) -> list[services.RestaurantResult]:
    return services.search_restaurants(user_id, filters)


@app.get("/api/restaurants/{restaurant_id}/menu", response_model=services.RestaurantResult)
def get_menu(restaurant_id: str, user_id: UserId) -> services.RestaurantResult:
    return services.get_menu(user_id, restaurant_id)


@app.get("/api/cart", response_model=services.Cart)
def view_cart(user_id: UserId) -> services.Cart:
    return services.view_cart(user_id)


@app.post("/api/cart/items", response_model=services.Cart)
def add_to_cart(data: services.CartItemInput, user_id: UserId) -> services.Cart:
    return services.add_to_cart(user_id, data)


@app.post("/api/orders/preview", response_model=services.OrderPreview)
def preview_order(
    user_id: UserId,
    data: services.PreviewOrderInput | None = None,
) -> services.OrderPreview:
    return services.preview_order(user_id, data or services.PreviewOrderInput())


@app.post("/api/orders", response_model=services.Order, status_code=201)
def place_order(data: services.PlaceOrderInput, user_id: UserId) -> services.Order:
    return services.place_order(user_id, data)


@app.get("/api/orders/{order_id}", response_model=services.Order)
def track_order(order_id: UUID, user_id: UserId) -> services.Order:
    return services.track_order(user_id, order_id)


@app.post("/api/orders/{order_id}/cancel", response_model=services.Order)
def cancel_order(order_id: UUID, user_id: UserId) -> services.Order:
    return services.cancel_order(user_id, order_id)
