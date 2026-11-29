# Changelog

## v0.1.0: walking skeleton (2026-11-29)

### Added
- **Commerce sandbox**: seeded deterministic state, 16 tools served over MCP
  (spec 2026-07-28, Python SDK v2) with side-effect metadata, and 47 tasks
  across 7 intents with state-diff checkers. A run fails if it makes any change
  it wasn't asked to make.
- **Baseline mode**: every tool, raw tool results, fixed medium effort.
- **TokenOS V0**: heuristic controller with `DIRECT`, `TOOL_LIGHT` and
  `MULTI_STEP` templates; per-component budgets; effort setting; per-call cap
  and per-task ledger; BM25 + name-boost tool retrieval within the schema
  budget; cache-ordered prompt compiler; tool-result compaction with evidence
  refs; truncation guard.
- **LLM adapters**: deterministic mock (offline, simulated prefix cache) and
  OpenAI Responses API.
- **Storage**: runs, per-call usage with component breakdown, events and
  artifacts in Postgres or SQLite.
- **API**: `POST /v1/runs`, `GET /v1/runs/{id}`, `GET /v1/runs/{id}/events`,
  `GET /v1/tasks`, `GET /healthz`. Redis queue and worker, with in-process
  fallback.
- **Dashboard**: token waterfall, per-step input tokens and cache accounting.
- **Eval CLI**: `runs.csv` and `summary.csv` with success, tokens per success,
  cost per success, cache ratio, p50/p95 latency and tool recall;
  `--assert-smoke` gate.
- **Deployment**: Dockerfile, docker-compose (api, worker, postgres, redis,
  mcp-commerce, dashboard) and GitHub Actions (lint, tests on Postgres, Redis
  queue round-trip, smoke benchmark, Docker build and GHCR publish).
- **Lockfiles**: `requirements.lock` (runtime) and `requirements-dev.lock`.

### Fixed during development
- The controller classified reservation tasks as `DIRECT`, which exposes zero
  tools, because they contain no "tool words". Fixed: any action verb or
  entity now implies tools.
- BM25 alone ranked `refund_order` and `find_product` outside the top-k. On
  the first sweep TokenOS solved only 20 of 47 tasks. Fixed with a
  product-quantity query hint, a tool-name match boost, and top-k raised to
  8/10. This is the failure mode v0.2's dependency bundling targets.
