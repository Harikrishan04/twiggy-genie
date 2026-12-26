# Architecture

One FastAPI process with three parts.

```
Browser ──► Genie (app/genie.py) ──MCP──┐
                                        ├──► /mcp (app/mcp_server.py) ──► app/services.py ──► Postgres
External MCP client ────────────────────┘
```

| File | Job |
|---|---|
| `app/services.py` | Every business and safety rule |
| `app/mcp_server.py` | Eight typed tools; thin wrappers over services |
| `app/genie.py` | Plain tool-calling loop (at most 8 steps), no agent framework |
| `app/main.py` | REST routes, chat stream, serves the page and `/mcp` |
| `app/static/index.html` | Chat, tool-call cards, cart, confirm buttons |

Genie calls `/mcp` with the user’s own token, like any other client. The model is reached through an OpenAI-compatible API, set by `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`.

## Why one Postgres database

The data is relational and fixed in shape. Diet, allergen and price rules need exact filters, and ordering needs transactions.

Tables: `users`, `restaurants`, `dishes`, `carts`, `cart_items`, `order_confirmations`, `orders`, `order_items`, `order_events`.

## Identity

Passwords are hashed with Argon2. Tokens are signed (HS256) and last 24 hours. The user id comes only from the verified token, never from a request body or tool argument.

## The confirmation id

1. `preview_order` re-checks the whole cart and saves a row holding a fingerprint of dishes, quantities, prices and the user’s budget. It expires after 5 minutes.
2. `place_order` consumes that row with one atomic update, re-checks the cart, and compares the fingerprint. Any mismatch rolls the transaction back.

So an id can’t be invented, reused, used by another user, or used after the cart, price or budget changes.

This proves a preview happened, **not** that a person agreed. Genie adds that: `place_order` is not in the model’s tool list, and the id is hidden from the model. Python places the order only after the Confirm button or an exact `yes`. Only a user click can acknowledge over-budget or above-₹2,000 orders.

External clients must set `acknowledge_over_budget` or `acknowledge_high_value` themselves. The server cannot verify a human there.

## Guardrails

| Rule | Where it is enforced |
|---|---|
| Allergens and diet | search, menu, add, preview, place |
| Closed restaurant, other city | search, add, preview, place |
| One restaurant per cart | add |
| Over budget, above ₹2,000 | preview |
| Allergen spelling | API validation and database constraint |
| Injected restaurant text | `description` is never returned by any tool |
| Off-topic requests | prompt only |

Diet means: veg = veg dishes; jain = Jain-friendly and veg; eggetarian = veg or egg; nonveg = all.

## Ask or act

Genie searches when the message names a food, restaurant, cuisine, meal or constraint. Price and spice are optional. It asks one short question only when there is nothing to search on, or a reference is unclear (“make it two” with an empty cart). This rule lives in the system prompt, so it is less certain than the code rules above.

For open requests it shows options and adds nothing until the user picks.

## Keeping requests small

The model gets compact tool results, short tool schemas and the last 3 user turns. The browser still receives full results. Gemini’s per-call signature (`extra_content`) is kept and sent back, as its tool calls require.

## Orders and delivery time

`PLACED → ACCEPTED (30 s) → PREPARING (90 s) → OUT_FOR_DELIVERY (180 s) → DELIVERED (300 s)`. Status advances when the order is read. Cancel works only while `PLACED` or `ACCEPTED`.

ETA = preparation minutes + straight-line distance from the city centre × a city factor (3.0–4.0 minutes per km). Search uses the quickest eligible dish; a cart preview uses the slowest dish in the cart.

## How it was built

Work was split into tasks in `TASKS.md`, one branch and pull request each, with CI and a separate review agent. Git history records the fixes that review and evals led to.
