# Twiggy Genie

Python 3.11+ and FastAPI scaffold. Features are tracked in TASKS.md;
application behavior follows ARCHITECTURE.md.

## Setup with native Postgres

1. Copy `restaurants.json`, `dishes.json`, `intents.json` from the dataset into `data/`.
2. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. If `.env` does not exist, copy `.env.example` to `.env`, then set `DATABASE_URL`
   for your local Postgres database on `localhost:5432`. Keep `.env` private;
   it is ignored by Git. Set `JWT_SECRET` to a private random value of at least
   32 bytes. Do not overwrite an existing `.env`.
4. Ensure the database named in `DATABASE_URL` exists. Apply the existing schema
   using the connection from `.env`:

   ```bash
   python - <<'PYTHON'
   import os
   from pathlib import Path
   import psycopg
   from dotenv import load_dotenv

   load_dotenv('.env')
   with psycopg.connect(os.environ['DATABASE_URL']) as conn:
       conn.execute(Path('db/schema.sql').read_text())
   PYTHON
   ```

5. For an existing database created before T03, run `python -m scripts.migrate`
   to add the profile address column while preserving users. This command is
   idempotent and also works after applying the fresh schema.
6. `python -m scripts.seed`
7. `pytest -q`
8. `uvicorn app.main:app --reload` and open <http://127.0.0.1:8000>.

Run these commands from the repository root. Seeding and database tests load
`.env`; CI supplies `DATABASE_URL` through its environment. Tests expect the
seeded database (120 restaurants and 3000 dishes). The seed integration test
creates a uniquely named temporary database, applies the schema, and seeds it
twice to verify every field and ID and check for duplicates. The database role
must have `CREATEDB` permission. The test drops only its temporary database;
it does not reset or modify the existing application database.

## Optional Docker Postgres

Native Postgres does not require Docker. For a separate Docker-based setup,
`docker compose up -d` starts the existing Postgres service on port 5432.
Use the example database credentials in `.env`, then follow the schema and
seed steps above. Do not start it while native Postgres occupies port 5432.

## Layout and CI

- `app/main.py` serves the static page and thin auth/profile REST routes.
- `app/services.py` holds auth and profile rules; `app/mcp_server.py` and
  `app/genie.py` reserve the MCP wrappers and plain tool-calling loop.
- `scripts/seed.py` and `db/schema.sql` contain the existing database setup.
- `evals/run.py` reserves the evaluation harness for T11.
- `.github/workflows/ci.yml` runs on pull requests and main pushes, provisions
  Postgres, applies the schema, seeds data, compiles Python, and runs pytest.

No ordering, MCP, LLM, or evaluation features are implemented by this scaffold.

## Authentication and profile API

- `POST /api/signup`: JSON `email`, `password` (8–1024 characters), `city`,
  and optional `address`, `diet`, `allergens`, `default_budget`; returns
  `{"token": "..."}` with HTTP 201. Defaults are empty address/allergens,
  `nonveg` diet, and no default budget. Duplicate emails return 409.
- `POST /api/login`: JSON `email`, `password`; returns `{"token": "..."}`.
- `GET /api/profile`: returns the current user's profile.
- `PATCH /api/profile`: changes any of `address`, `city`, `diet`, `allergens`,
  `default_budget`. Omitted fields stay unchanged; a null budget clears it.
- `POST /api/eval/token`: no login required. JSON example:
  `{"diet":"jain","allergens":["milk"],"city":"Mumbai","budget":500}`.
  Every call creates a separate eval-only user and returns exactly
  `{"token": "..."}`. All four input fields are required.

Profile requests use `Authorization: Bearer <token>`. Tokens are signed with
`JWT_SECRET` using HS256 and expire after 24 hours; passwords are salted and
hashed with Argon2 via pwdlib. Identity comes exclusively from the verified
token. Profile bodies reject extra fields, including user IDs and coordinates.
Diet is `veg`, `jain`, `eggetarian`, or `nonveg`; budgets are integer rupees
from 0 through 2,147,483,647 (the database storage limit). Allergen lists are stored as supplied for later menu/cart validation.

Supported cities are Bengaluru, Chennai, Delhi, Hyderabad, Mumbai, and Pune,
exactly the cities in the dataset. All users in a city use the same fixed
centre coordinates in `app/services.py`, including after a city change.
Address text is descriptive only; no address geocoding is performed. This is
a deliberate location simplification for the dataset and evaluation API.

CI sets a dummy `JWT_SECRET` and never uses a real signing secret. Auth tests
create disposable databases and cover signup/login, password hashing, profile
isolation, validation, expired/tampered tokens, the eval contract, and upgrading
an existing schema. As with seed tests, the local DB role needs `CREATEDB`.

## Restaurant discovery API

Both endpoints require `Authorization: Bearer <token>` and use the caller's
current city, diet and allergens:

- `GET /api/restaurants`: optional `cuisine` (case-insensitive exact match),
  `veg` (`true` for veg dishes, `false` for egg/nonveg dishes), `max_price`
  (per-dish rupees), `min_rating` (restaurant rating, 0–5), `max_eta`
  (minutes), and `limit` (1–50, default 20). Numeric bounds are inclusive.
  Returns open restaurants with at least one matching dish, ordered by rating
  descending then ID. Limits apply after all filters.
- `GET /api/restaurants/{restaurant_id}/menu`: returns an open restaurant and
  its eligible dishes. Missing, closed and other-city restaurants return 404.
  An open restaurant with no eligible dishes returns an empty menu.

Each restaurant includes `eta_minutes` and up to 100 matching dishes ordered
by ID. Restaurant descriptions are never selected or returned. Diet and
allergen filtering cannot be relaxed by search parameters. `max_price` is an
explicit discovery filter; the saved default budget is not automatically a
per-dish price limit, and these endpoints do not create carts or orders.

ETA uses the quickest eligible dish's preparation time plus rounded Haversine
travel time from the fixed city centre, with the factors in `app/services.py`.
Preparation considers all eligible dishes before the 100-dish response cap.
For an empty menu, the prep component is zero. Search and menu share the same
calculation, though search price/veg filters can change the eligible dishes.
The dataset has no user coordinates beyond city centres; addresses are not
geocoded. `is_open` is the source of availability; opening-hour strings are
not interpreted. A restaurant closing between requests disappears on the
next search/menu request.
