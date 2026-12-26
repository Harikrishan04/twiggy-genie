# ARCHITECTURE: Twiggy Genie (Python)

One FastAPI process, three clear parts:

```
Genie page -> app/genie.py --MCP--> /mcp (app/mcp_server.py) -> app/services.py -> Postgres
External assistants ------MCP-----> /mcp
```

- `services.py` holds every rule. REST routes and MCP tools only call it.
- MCP server: official `mcp` Python SDK, Streamable HTTP, bearer token per user,
  Pydantic input and output models.
- Genie: a plain loop. Send messages and tool schemas to the LLM, run the tool calls, repeat
  (max 8 steps). It uses the same MCP tools as any other client.

## Consent (two separate guarantees)
1. Server: `place_order` needs a fresh, unused confirmation id bound to the current cart.
   This proves a preview happened. It does NOT prove a person agreed.
2. Genie: `place_order` is left out of the LLM's tool list. After a preview, Python waits for
   the Confirm button (or an exact "yes") and only then calls the tool. Above 2000 rupees it
   asks a second time.

REST and external MCP clients: two independent acknowledgement rules guard `preview_order`:
- If `total` exceeds the user's `default_budget` (`over_budget=true`), `preview_order` returns
  no confirmation id unless `acknowledge_over_budget=true`.
- If `total` exceeds 2000 rupees (`requires_reconfirm=true`), `preview_order` returns no
  confirmation id unless `acknowledge_high_value=true`.
Both rules apply; when both limits are exceeded, both flags must be `true` before a confirmation
id is minted. The server cannot verify that a human agreed there; that rests on the client's tool
approval. Say this openly.

## Injected restaurant text
MCP tools do not return `description` at all, so the model never reads it.

## Order rules
- One cart per user, one restaurant per cart.
- `preview_order` and `place_order` re-check open status, diet, allergens, prices and `default_budget` (bound in `cart_hash`).
- `place_order` runs in one transaction and consumes the id atomically:
  `UPDATE order_confirmations SET used=true WHERE id=%s AND user_id=%s AND NOT used
   AND expires_at > now() RETURNING cart_hash`; no row means refuse, hash mismatch rolls back.
- Diet: veg = veg dishes; jain = jain_friendly and veg; eggetarian = veg or egg; nonveg = all.

## 6. ETA calculation

`eta_minutes = prep_minutes + travel_minutes`
`travel_minutes = round(haversine_km(restaurant.lat, restaurant.lng, user_city_centroid) * city_traffic_factor)`

Dataset has no per-user address, so the eval test-token endpoint only gives
`city` — we use a fixed centroid lat/lng per city as the user's location.
This is a documented simplification, not a hidden assumption — call it out
in the walkthrough.

## 7. Order lifecycle

`PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`, advanced by a
timer-driven simulator (checked lazily on `track_order` read, or a periodic
job). `cancel_order` only valid while status is `PLACED` or `ACCEPTED`.

## 8. Ask or act
Ask one question when the request has no food, cuisine or constraint to search on, or refers to
something that does not exist ("make it two" with an empty cart). Otherwise act.

Restaurant ETA uses the fixed city centres above and documented factors in
`app/services.py` (minutes per kilometre): Bengaluru 4.0, Chennai 3.5, Delhi
3.0, Hyderabad 3.5, Mumbai 4.0, Pune 3.5. Travel is rounded to the nearest
minute. The restaurant prep component is the shortest `prep_minutes` among
that restaurant's eligible dishes after diet and allergen filtering, before
the response cap;
search applies the same dish filters (including max price/veg) when those are
provided. Thus ETA represents the quickest eligible dish, not a restaurant-wide
average. Search orders by rating descending then restaurant id ascending and
caps results at 50; menus order dishes by id and cap at 100. Restaurant
`description` is excluded from all response models and queries.
