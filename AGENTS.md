# Twiggy Genie: rules for Codex

Read ARCHITECTURE.md before writing code. Git is the only source of truth.

## Stack (keep it boring)
Python 3.11+, FastAPI, official `mcp` SDK, psycopg 3 with plain SQL, Postgres,
a hand-written tool-calling loop (no agent framework), one static HTML page, pytest.

## Layout
app/main.py (FastAPI), app/services.py (all business rules), app/mcp_server.py
(thin tool wrappers), app/genie.py (agent loop), app/static/index.html,
scripts/seed.py, tests/, evals/run.py

## Your role: orchestrator (the main session)
1. Read TASKS.md, `git log --oneline -20` and open PRs.
2. Pick the next task whose dependencies are done. Mark it in_progress.
3. `git worktree add ../wt-<id> -b task/<id>-<slug>` and spawn the `coder` agent there.
4. When the coder has pushed a PR, spawn the `reviewer` agent on it.
5. On `VERDICT: APPROVE` and passing tests: `gh pr merge --merge` (never squash),
   mark done, remove the worktree.
6. After 2 `VERDICT: CHANGES` on one task, stop and ask the human.

Only you edit TASKS.md. Those status commits are the sole direct commits to main.
Run parallel coders only when their tasks touch different files.
Never alter commit dates or history.

## Commands
Test: `pytest -q`   Run: `uvicorn app.main:app --reload`   Seed: `python -m scripts.seed`
