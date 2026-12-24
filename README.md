# Twiggy Genie

Python 3.11+ and FastAPI scaffold. Features are tracked in TASKS.md;
application behavior follows ARCHITECTURE.md.

## Setup with native Postgres

1. Copy `restaurants.json`, `dishes.json`, `intents.json` from the dataset into `data/`.
2. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. If `.env` does not exist, copy `.env.example` to `.env`, then set `DATABASE_URL`
   for your local Postgres database on `localhost:5432`. Keep `.env` private;
   it is ignored by Git. Do not overwrite an existing `.env`.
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

5. `python -m scripts.seed`
6. `pytest -q`
7. `uvicorn app.main:app --reload` and open <http://127.0.0.1:8000>.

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

- `app/main.py` serves the static scaffold in `app/static/index.html`.
- `app/services.py`, `app/mcp_server.py`, and `app/genie.py` reserve the business
  rules, thin MCP wrappers, and plain tool-calling loop respectively.
- `scripts/seed.py` and `db/schema.sql` contain the existing database setup.
- `evals/run.py` reserves the evaluation harness for T11.
- `.github/workflows/ci.yml` runs on pull requests and main pushes, provisions
  Postgres, applies the schema, seeds data, compiles Python, and runs pytest.

No ordering, MCP, LLM, or evaluation features are implemented by this scaffold.
