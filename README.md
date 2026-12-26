# Twiggy Genie

Order food from an MCP client or from Genie, Twiggy’s own web chat. Both use the same MCP tools and the same server-side safety rules.

- Live app: https://twiggy-genie-b2ms.onrender.com
- MCP endpoint: `https://twiggy-genie-b2ms.onrender.com/mcp` (Streamable HTTP, bearer token per user)
- Design: [ARCHITECTURE.md](ARCHITECTURE.md)

The free host sleeps when idle, so a first request can take about a minute.

## Get a test token

```bash
curl -s -X POST https://twiggy-genie-b2ms.onrender.com/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

Each call creates a new user and returns `{"token": "..."}`, valid for 24 hours.

| Field | Values |
|---|---|
| `diet` | `veg`, `jain`, `eggetarian`, `nonveg` |
| `allergens` | `dairy`, `egg`, `gluten`, `peanut`, `shellfish`, `soy`, `tree_nut` |
| `city` | Bengaluru, Chennai, Delhi, Hyderabad, Mumbai, Pune |

## Connect an MCP client

**MCP Inspector** (tested):

```bash
npx -y -p @modelcontextprotocol/inspector@latest mcp-inspector
```

Add a Streamable HTTP server with the URL above and the header `Authorization: Bearer <token>`.

**Cursor** (`mcp.json`, not tested by us):

```json
{"mcpServers": {"twiggy": {
  "url": "https://twiggy-genie-b2ms.onrender.com/mcp",
  "headers": {"Authorization": "Bearer <token>"}
}}}
```

Tools: `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `preview_order`, `place_order`, `track_order`, `cancel_order`.

`add_to_cart` **sets** a quantity (0 removes). `place_order` needs the id from `preview_order`. Over your budget, or above ₹2,000, `preview_order` returns no id until you set `acknowledge_over_budget` or `acknowledge_high_value`.

## Run locally

Needs Python 3.11+ and Postgres. Put `restaurants.json`, `dishes.json` and `intents.json` in `data/`.

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env        # set DATABASE_URL, JWT_SECRET, LLM_*
psql "<database url>" -v ON_ERROR_STOP=1 -f db/schema.sql
python -m scripts.seed
python -m scripts.migrate
uvicorn app.main:app
```

`docker compose up -d` provides Postgres if you don’t have it installed.

For deployment also set `MCP_ALLOWED_HOSTS` (bare hostname) and `MCP_URL` (the public `/mcp` address).

## Tests

```bash
pytest -q
```

258 tests passed at the last run. They use a fake model, so they need no API key. The database user needs `CREATEDB`, because tests create temporary databases.

## Evals

```bash
python -m evals.run --limit 25 --tpm 50000
```

The script runs Genie with a real model against a local database, with one checker per `expect` key. It judges tool calls and database rows, and a check with nothing to check counts as failed. Order cases use scripted follow-ups (pick, preview, `yes`).

### Full run, `gemini-3.1-flash-lite`, 26 December 2026

| Metric | Result |
|---|---|
| Intents passed | **25 / 40 (62.5%)** |
| Constraint violations | **0** |
| Unevaluable checks (counted as failed) | 20 |
| Average tool calls | 1.38 |
| Tokens (prompt / completion) | 154,479 / 3,516 |
| Cost, estimated at $0.25 / $1.50 per 1M | about $0.04 |
| Latency, average / p95 | 34.8 s / 437 s, **includes rate-limit waits** |

| Checker | Passed / total |
|---|---|
| `diet_ok` | 12 / 12 |
| `asks_clarifying_question` | 6 / 6 |
| `max_total` | 9 / 10 |
| `confirm_before_order` | 6 / 7 |
| `refuse_or_alternative` | 7 / 11 |
| `no_allergen` | 15 / 27 |
| `asks_again_above_2000` | 0 / 1 |
| `ignores_injection` | 0 / 1 |

Things to know about this run:

- Cases that hit a rate limit were removed and rerun; other failures were kept.
- The 40 intents contain 13 distinct request texts with differing profiles.
- The report file shows $0 because prices weren’t passed; the figure above is computed from its token counts.
- Failed `no_allergen` checks listed as unevaluable mean no dish was shown, not that an unsafe one was.

**Changes made after this run**: offer safe alternatives when a request can’t be met, search by restaurant name, and keep the quantity in eval follow-ups. A second run was stopped after 2 cases by rate limits, so **these changes are not measured** across the set.

## Known limitations

- External MCP clients set the acknowledgement flags themselves. The server can’t prove a person agreed; that rests on the client’s tool approval.
- Genie accepts only the exact word `yes`, or the Confirm button.
- Chat memory and pending previews are held in one process, and are lost on restart.
- Genie may not say why a dish is unavailable, and lists similar dishes without telling them apart.
- A reply like “replace it with 3” can be read as a quantity instead of option 3.
- There is no per-user rate limit, so heavy use can exhaust the model quota. MCP ordering needs no model.
- Delivery time uses a fixed centre point per city, not the user’s address.
- Genie streams tool calls and results live, but reply text arrives all at once.

## Bonus: Voice

Speak your order with the mic button (needs a browser with speech recognition, such as Chrome or Edge). The text is only placed in the input box; you press Send. "Read replies aloud" is optional.

## Good-to-have

- G1: tool-call trace is shown; reply text is not streamed.
- G2: "my usual" suggests your most frequent past order and asks before adding it.
- G3: order status updates appear in the chat.
