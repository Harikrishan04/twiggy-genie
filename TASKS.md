# TASKS.md — single source of truth for task state

Orchestrator edits this file to create/assign/advance tasks. Status values:
`todo | in_progress | review | changes_requested | done`.
Every status change is its own commit: `[tasks] <id> -> <status>`.

Branch naming: `task/<id>-<slug>`. One PR per task, PR title = task id + title.

## Day 1 — foundation (no fan-out yet, everything else blocks on this)

- [x] **T01 — repo scaffold & CI** `task/t01-scaffold` — `done`
  Python layout from AGENTS.md, pytest CI on PR,
  `.env.example`, docker-compose for local Postgres. No feature code.
- [x] **T02 — DB schema + seed script** `task/t02-schema-seed` (needs T01) — `done`
  `db/schema.sql` as in the repo. Seed script loads
  `restaurants.json` / `dishes.json` verbatim, preserves ids. Idempotent
  (safe to re-run).
- [x] **T03 — auth + user profile** `task/t03-auth` (needs T02) — `done`
  Signup/login, profile (address/city, diet, allergens, default budget),
  `POST /api/eval/token` per the brief's exact contract.

## Day 2 — commerce core (parallel once T03 lands)

- [x] **T04 — restaurants & menu endpoints** `task/t04-restaurants` (needs T02) — `done`
  `search_restaurants` (cuisine/veg/price/rating/ETA filters), `get_menu`,
  closed-restaurant exclusion, ETA calc (ARCHITECTURE.md, ETA).
- [x] **T05 — cart endpoints + guardrails** `task/t05-cart` (needs T03, T04) — `done`
  `add_to_cart`, `view_cart`, allergen/diet re-validation on every add
  (ARCHITECTURE.md, Order rules).
- [x] **T06 — preview/place/track/cancel + confirmation-id + simulator** — `done`
  `task/t06-order-lifecycle` (needs T05)
  The confirmation-id flow (ARCHITECTURE.md, Consent), lifecycle state machine,
  timer-driven status simulator, >₹2000 reconfirm flag.

## Day 3 — MCP surface + agent skeleton

- [x] **T07 — MCP server, all 8 tools** `task/t07-mcp-server` (needs T06) — `done`
  Typed schemas, bearer auth middleware, tool-error shapes, verified against
  MCP Inspector. `description` is never returned by any tool; test that
  all 8 injected restaurants leak no text.
- [x] **T08 — Genie agent skeleton** `task/t08-agent-skeleton` (needs T07) — `done`
  Plain Python tool loop over MCP, consent gate, ask-or-act rule
  (ARCHITECTURE.md), streaming chat page, live cart panel.

## Day 4 — agent quality + guardrail hardening + evals

- [x] **T09 — multi-turn edits & clarifying questions** `task/t09-agent-multiturn` — `done`
  (needs T08) "make it two", "swap X for something less spicy", ambiguous
  request → single clarifying question.
- [x] **T10 — guardrail hardening pass** `task/t10-guardrails` (needs T06, T09) — `done`
  Run the 8 known injected restaurants and allergen/diet/budget traps from
  `intents.json` with automated tests; fix any gap found. This is the task most likely to
  get a `changes_requested` review cycle — expected, document the before/after.
- [x] **T11 — eval harness** `task/t11-evals` (needs T09) — `done`
  Script runs all 40 intents end-to-end, one checker function per
  `expect` key (table in prior design notes), reports success/violations/
  avg tool calls/latency/cost, writes results into README.

## Day 5 — polish, deploy, bonus

- [x] **T12 — deploy** `task/t12-deploy` (needs T07, T08) — `done`
  API + MCP server + web app deployed and reachable; MCP endpoint usable
  from a real external client.
- [x] **T13 — README + walkthrough prep** `task/t13-docs` (needs T11, T12) — `done`
  Setup steps, how to get a test token, eval results table, the three
  walkthrough answers drafted (confirmation-id rationale, ask-vs-act logic,
  one eval failure + fix — pull directly from T10's documented cycle).
- [ ] **T14 — bonus (pick 1–2)** `task/t14-bonus` (needs T12, time permitting) — `todo`
  Streaming trace (G1) and preference memory (G2) are the cheapest bonus
  points relative to effort; live tracking (G3) next if time allows.
  Status: the tool-call trace from G1 is built; replies are not streamed token
  by token. G2 and G3 are not built.

Dependencies are the `(needs ...)` notes above. T11 also needs T10.
