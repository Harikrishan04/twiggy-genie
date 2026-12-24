# Twiggy Genie

Python build. Setup files only so far; the app is built through TASKS.md.

## Setup
1. Copy `restaurants.json`, `dishes.json`, `intents.json` from the dataset into `data/`.
2. `python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
3. `cp .env.example .env` and fill it in.
4. `docker compose up -d`
5. `docker compose exec -T db psql -U postgres -d twiggy < db/schema.sql`
6. `python -m scripts.seed`

## Start building with Codex
`git init -b main`, commit, create a public GitHub repo, push, `gh auth login`,
then run `codex` in the repo and say:
"Act as orchestrator. Do the next task in TASKS.md using the coder and reviewer agents."
