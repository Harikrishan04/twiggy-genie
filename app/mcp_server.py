"""MCP server (mcp==2.4.1) exposing thin typed wrappers over app/services.py."""

import os
from collections.abc import Callable
from typing import Annotated, TypeVar
from uuid import UUID

import anyio
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import AccessToken, TokenVerifier
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import AnyHttpUrl, BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.types import ASGIApp, Receive, Scope, Send

from app import services

T = TypeVar("T")

DEFAULT_ALLOWED_HOSTS = ("127.0.0.1:*", "localhost:*", "[::1]:*")
DEFAULT_ALLOWED_ORIGINS = ("http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*")
# Not exposed over the wire when resource_server_url is None; required by AuthSettings.
_PLACEHOLDER_ISSUER_URL = AnyHttpUrl("http://localhost")

SERVER_INSTRUCTIONS = (
    "Twiggy Genie food-ordering tools. Every call is scoped to the authenticated bearer token user. "
    "add_to_cart SETS a dish's quantity (pass 0 to remove it). "
    "Orders exceeding the user's default_budget require preview_order(acknowledge_over_budget=true) "
    "and orders above 2000 rupees require preview_order(acknowledge_high_value=true) to issue a "
    "confirmation_id before place_order can run; both rules apply when both limits are exceeded."
)


class SearchRestaurantsOutput(BaseModel):
    """Object wrapper so search results always match an object JSON output schema."""

    restaurants: list[services.RestaurantResult]


class BearerTokenVerifier(TokenVerifier):
    """Validate MCP bearer tokens using the existing services.authenticate check."""

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            user_id = await anyio.to_thread.run_sync(services.authenticate, token)
        except services.ServiceError as exc:
            if exc.status_code == 401:
                return None
            raise
        return AccessToken(
            token=token,
            client_id=str(user_id),
            subject=str(user_id),
            scopes=[],
        )


def _csv_env(name: str, defaults: tuple[str, ...]) -> list[str]:
    raw = os.environ.get(name, "")
    values = [item.strip() for item in raw.split(",") if item.strip()]
    return values or list(defaults)


def transport_security_settings() -> TransportSecuritySettings:
    """Build DNS rebinding / host allowlist settings from environment variables."""
    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=_csv_env("MCP_ALLOWED_HOSTS", DEFAULT_ALLOWED_HOSTS),
        allowed_origins=_csv_env("MCP_ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS),
    )


def _current_user_id() -> UUID:
    token = get_access_token()
    if token is None or not token.subject:
        raise ToolError("Authentication required")
    try:
        return UUID(token.subject)
    except ValueError as exc:
        raise ToolError("Invalid authentication context") from exc


def _run_service(fn: Callable[..., T], *args: object, **kwargs: object) -> T:
    try:
        return fn(*args, **kwargs)
    except services.ServiceError as exc:
        raise ToolError(exc.detail) from exc
    except ValidationError as exc:
        messages = "; ".join(err.get("msg", "Invalid input") for err in exc.errors())
        raise ToolError(messages or "Invalid input") from exc


def build_mcp_server() -> MCPServer:
    """Create an MCPServer with all 8 Twiggy Genie tools bound to bearer auth."""
    server = MCPServer(
        name="twiggy-genie",
        title="Twiggy Genie",
        instructions=SERVER_INSTRUCTIONS,
        token_verifier=BearerTokenVerifier(),
        auth=AuthSettings(
            issuer_url=_PLACEHOLDER_ISSUER_URL,
            resource_server_url=None,
            validate_token_resource=False,
        ),
        log_level=None,
    )

    @server.tool(
        description=(
            "Search open restaurants in the authenticated user's city, filtered by the user's diet "
            "and allergen restrictions. Restaurant descriptions are never returned."
        ),
        structured_output=True,
    )
    def search_restaurants(
        cuisine: Annotated[
            str | None,
            Field(min_length=1, max_length=100, description="Optional cuisine filter (case-insensitive exact match)."),
        ] = None,
        restaurant_name: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=100,
                description="Optional restaurant name filter (case-insensitive substring match).",
            ),
        ] = None,
        dish_name: Annotated[
            str | None,
            Field(
                min_length=1,
                max_length=100,
                description="Optional dish name filter (case-insensitive substring match).",
            ),
        ] = None,
        veg: Annotated[
            bool | None,
            Field(description="Set true for only vegetarian dishes, false for only egg/non-veg dishes."),
        ] = None,
        max_price: Annotated[
            int | None,
            Field(ge=0, description="Keep only dishes priced at or below this amount in rupees."),
        ] = None,
        min_spice: Annotated[
            int | None,
            Field(ge=0, le=5, description="Minimum dish spice level (0 to 5)."),
        ] = None,
        max_spice: Annotated[
            int | None,
            Field(ge=0, le=5, description="Maximum dish spice level (0 to 5)."),
        ] = None,
        min_rating: Annotated[
            float | None,
            Field(ge=0, le=5, description="Minimum restaurant rating (0 to 5)."),
        ] = None,
        max_eta: Annotated[
            int | None,
            Field(ge=0, description="Maximum estimated delivery time in minutes."),
        ] = None,
        limit: Annotated[
            int,
            Field(ge=1, le=services.MAX_SEARCH_RESULTS, description="Maximum number of restaurants to return (1 to 50)."),
        ] = 20,
    ) -> SearchRestaurantsOutput:
        user_id = _current_user_id()
        filters = _run_service(
            services.RestaurantSearch,
            cuisine=cuisine,
            restaurant_name=restaurant_name,
            dish_name=dish_name,
            veg=veg,
            max_price=max_price,
            min_spice=min_spice,
            max_spice=max_spice,
            min_rating=min_rating,
            max_eta=max_eta,
            limit=limit,
        )
        results = _run_service(services.search_restaurants, user_id, filters)
        return SearchRestaurantsOutput(restaurants=results)

    @server.tool(
        description=(
            "Get the menu for an open restaurant in the authenticated user's city, filtered by "
            "the user's diet and allergen restrictions. Restaurant descriptions are never returned."
        ),
        structured_output=True,
    )
    def get_menu(
        restaurant_id: Annotated[
            str,
            Field(min_length=1, max_length=100, description="ID of the open restaurant in the user's city."),
        ],
        max_price: Annotated[
            int | None,
            Field(ge=0, description="Keep only dishes priced at or below this amount in rupees."),
        ] = None,
        min_spice: Annotated[
            int | None,
            Field(ge=0, le=5, description="Minimum dish spice level (0 to 5)."),
        ] = None,
        max_spice: Annotated[
            int | None,
            Field(ge=0, le=5, description="Maximum dish spice level (0 to 5)."),
        ] = None,
    ) -> services.RestaurantResult:
        user_id = _current_user_id()
        return _run_service(
            services.get_menu,
            user_id,
            restaurant_id,
            max_price=max_price,
            min_spice=min_spice,
            max_spice=max_spice,
        )

    @server.tool(
        description=(
            "Update the authenticated user's cart for a dish. "
            "IMPORTANT: quantity SETS the exact quantity for that dish (it does NOT add to the existing quantity). "
            "Pass quantity=0 to remove the dish from the cart. "
            "Validates open status, diet, allergens, and single-restaurant cart rules on every add."
        ),
        structured_output=True,
    )
    def add_to_cart(
        dish_id: Annotated[
            str,
            Field(min_length=1, max_length=100, description="ID of the dish to set or remove in the cart."),
        ],
        quantity: Annotated[
            int,
            Field(
                strict=True,
                ge=0,
                le=services.MAX_CART_QUANTITY,
                description="Exact quantity to SET for this dish (0 removes it from the cart; max 50).",
            ),
        ],
    ) -> services.Cart:
        user_id = _current_user_id()
        item = _run_service(services.CartItemInput, dish_id=dish_id, quantity=quantity)
        return _run_service(services.add_to_cart, user_id, item)

    @server.tool(
        description="Return the authenticated user's current cart, item totals, budget flag, and above_2000 flag.",
        structured_output=True,
    )
    def view_cart() -> services.Cart:
        user_id = _current_user_id()
        return _run_service(services.view_cart, user_id)

    @server.tool(
        description=(
            "Re-validate the authenticated user's cart (open status, diet, allergens, prices) and preview the order "
            "with ETA and total. Returns a 5-minute confirmation_id bound to the current cart. "
            "If total exceeds the user's default_budget, returns over_budget=true with confirmation_id=null; "
            "call preview_order again with acknowledge_over_budget=true. "
            "Above 2000 rupees, returns requires_reconfirm=true with confirmation_id=null; "
            "call preview_order again with acknowledge_high_value=true. "
            "Both rules apply independently; when both limits are exceeded, both flags must be true "
            "to receive a confirmation_id."
        ),
        structured_output=True,
    )
    def preview_order(
        acknowledge_high_value: Annotated[
            bool,
            Field(
                strict=True,
                description="Set to true when the cart total exceeds 2000 rupees to obtain a confirmation_id.",
            ),
        ] = False,
        acknowledge_over_budget: Annotated[
            bool,
            Field(
                strict=True,
                description="Set to true when the cart total exceeds the user's default_budget to obtain a confirmation_id.",
            ),
        ] = False,
    ) -> services.OrderPreview:
        user_id = _current_user_id()
        options = _run_service(
            services.PreviewOrderInput,
            acknowledge_high_value=acknowledge_high_value,
            acknowledge_over_budget=acknowledge_over_budget,
        )
        return _run_service(services.preview_order, user_id, options)

    @server.tool(
        description=(
            "Place an order from the authenticated user's current cart using a fresh, unused confirmation_id "
            "returned by preview_order. Re-validates the cart and rejects mismatched, expired, or reused IDs."
        ),
        structured_output=True,
    )
    def place_order(
        confirmation_id: Annotated[
            UUID,
            Field(description="Fresh, unused confirmation_id returned by preview_order for the current cart."),
        ],
    ) -> services.Order:
        user_id = _current_user_id()
        data = _run_service(services.PlaceOrderInput, confirmation_id=confirmation_id)
        return _run_service(services.place_order, user_id, data)

    @server.tool(
        description="Get the current status and event history of one of the authenticated user's orders.",
        structured_output=True,
    )
    def track_order(
        order_id: Annotated[
            UUID,
            Field(description="ID of the order to track."),
        ],
    ) -> services.Order:
        user_id = _current_user_id()
        return _run_service(services.track_order, user_id, order_id)

    @server.tool(
        description=(
            "Cancel one of the authenticated user's orders. "
            "Cancellation is only allowed while the order status is PLACED or ACCEPTED."
        ),
        structured_output=True,
    )
    def cancel_order(
        order_id: Annotated[
            UUID,
            Field(description="ID of the order to cancel."),
        ],
    ) -> services.Order:
        user_id = _current_user_id()
        return _run_service(services.cancel_order, user_id, order_id)

    return server


def build_mcp_app() -> tuple[MCPServer, Starlette]:
    """Build a fresh MCPServer and its Streamable HTTP Starlette ASGI app at /mcp."""
    server = build_mcp_server()
    starlette_app = server.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=transport_security_settings(),
    )
    return server, starlette_app


class MCPMount:
    """Raw ASGI delegator so FastAPI lifespan can create a fresh session manager per startup."""

    def __init__(self) -> None:
        self.asgi: ASGIApp | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.asgi is None:
            raise RuntimeError("MCP server is not initialized; start the FastAPI app lifespan")
        await self.asgi(scope, receive, send)
