"""FastAPI entry point. Business rules live in services."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.routing import Route

from app import genie, services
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


def current_auth(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> tuple[UUID, str]:
    if credentials is None:
        raise services.ServiceError(401, "Bearer token required")
    user_id = services.authenticate(credentials.credentials)
    return user_id, credentials.credentials


def current_user(auth: Annotated[tuple[UUID, str], Depends(current_auth)]) -> UUID:
    return auth[0]


def current_token(auth: Annotated[tuple[UUID, str], Depends(current_auth)]) -> str:
    return auth[1]


UserId = Annotated[UUID, Depends(current_user)]
UserToken = Annotated[str, Depends(current_token)]


def _mcp_url() -> str:
    configured = os.environ.get("MCP_URL", "").strip()
    if configured:
        return configured
    port = os.environ.get("PORT", "").strip() or "8000"
    return f"http://127.0.0.1:{port}/mcp"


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


ORDER_EVENTS_POLL_SECONDS = 5.0
TERMINAL_ORDER_STATUSES = frozenset({"DELIVERED", "CANCELLED"})


def _order_status_event(order: services.Order) -> dict[str, str]:
    occurred_at = order.events[-1].occurred_at if order.events else order.placed_at
    return {
        "order_id": str(order.id),
        "status": order.status,
        "occurred_at": occurred_at.isoformat(),
    }


@app.get("/api/orders/{order_id}", response_model=services.Order)
def track_order(order_id: UUID, user_id: UserId) -> services.Order:
    return services.track_order(user_id, order_id)


@app.get("/api/orders/{order_id}/events")
async def order_events(
    order_id: UUID,
    user_id: UserId,
    request: Request,
) -> StreamingResponse:
    # Check existence and ownership before opening the SSE response so non-owners get 404.
    initial = await asyncio.to_thread(services.track_order, user_id, order_id)

    async def event_stream() -> AsyncIterator[str]:
        last_status: str | None = None
        current = initial
        while True:
            if current.status != last_status:
                last_status = current.status
                yield genie.format_sse(_order_status_event(current))
            if current.status in TERMINAL_ORDER_STATUSES:
                break
            if await request.is_disconnected():
                break
            await asyncio.sleep(ORDER_EVENTS_POLL_SECONDS)
            if await request.is_disconnected():
                break
            try:
                current = await asyncio.to_thread(services.track_order, user_id, order_id)
            except services.ServiceError:
                break

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/orders/{order_id}/cancel", response_model=services.Order)
def cancel_order(order_id: UUID, user_id: UserId) -> services.Order:
    return services.cancel_order(user_id, order_id)


@app.post("/api/chat")
async def chat(
    data: genie.ChatInput,
    auth: Annotated[tuple[UUID, str], Depends(current_auth)],
) -> StreamingResponse:
    user_id, token = auth
    mcp_url = _mcp_url()

    async def event_stream() -> AsyncIterator[str]:
        async for event in genie.run_genie_turn(
            mcp_url=mcp_url,
            user_token=token,
            user_id=user_id,
            conversation_id=data.conversation_id,
            messages=data.messages,
        ):
            yield genie.format_sse(event)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/chat/preview")
async def chat_preview(
    data: genie.ChatPreviewInput,
    token: UserToken,
) -> dict:
    return await genie.preview_order_via_mcp(
        mcp_url=_mcp_url(),
        user_token=token,
        acknowledge_over_budget=data.acknowledge_over_budget,
        acknowledge_high_value=data.acknowledge_high_value,
    )


@app.post("/api/chat/confirm", status_code=201)
async def chat_confirm(
    data: genie.ChatConfirmInput,
    token: UserToken,
) -> dict:
    return await genie.place_order_via_mcp(
        mcp_url=_mcp_url(),
        user_token=token,
        confirmation_id=data.confirmation_id,
    )


from fastapi.responses import JSONResponse
from pydantic import ValidationError


@app.exception_handler(ValidationError)
async def invalid_search(request, exc: ValidationError) -> JSONResponse:
    if exc.title != "RestaurantSearch":
        raise exc  # other validation errors are real bugs
    return JSONResponse(status_code=422, content={"detail": "Invalid search filters"})
