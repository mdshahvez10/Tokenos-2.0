# TokenOS

A budget-aware runtime for LLM agents. TokenOS decides what goes into each LLM
call: which tools, how much history, how much reasoning effort. It does this
under an explicit per-call cap and per-task budget, and it records exactly where
every token and rupee went.

**Status: v0.1, walking skeleton.** One sandbox domain (commerce, 16 MCP tools,
47 state-checked tasks), a heuristic controller (V0), and a full-context
baseline to compare against. See [CHANGELOG.md](CHANGELOG.md) and the roadmap
below.

## Architecture

```mermaid
flowchart LR
  C[Client / eval CLI] -->|POST /v1/runs| API[FastAPI]
  API -->|enqueue| Q[(Redis)]
  Q --> W[Worker]
  W --> R[Run loop]
  R --> CTL[Token Controller V0<br/>policy templates]
  R --> TM[Tool Manager<br/>BM25 top-k under schema budget]
  R --> PC[Prompt Compiler<br/>stable to volatile order]
  PC --> LLM[LLM adapter<br/>mock or OpenAI Responses]
  LLM -->|tool calls| MCP[MCP adapter, SDK v2]
  MCP --> ENV[Commerce sandbox MCP server]
  ENV -->|raw result| ART[(Artifacts)]
  ENV -->|compacted result + evidence ref| R
  R --> L[Ledger<br/>per-call cap + per-task budget]
  R --> DB[(Postgres: runs, usage_events,<br/>run_events, artifacts)]
  DB --> D[Streamlit dashboard]
```

| Module | File | What it does |
|---|---|---|
| Controller | `tokenos/controller.py` | Picks a policy template from task features; sets component budgets, tool top-k, reasoning **effort** |
| Ledger | `tokenos/ledger.py` | Per-task cumulative budget; reconciles against provider-reported usage after every call |
| Tool Manager | `tokenos/tools/registry.py` | Measures schema tokens; BM25 + name-match retrieval within the tool-schema budget |
| Prompt Compiler | `tokenos/compiler.py` | Orders sections system → tools → task → trajectory for prefix caching; externalizes old results when over budget |
| Compaction | `tokenos/compaction.py` | Stores raw tool results as artifacts; puts a depth-limited projection + evidence ref in context |
| Run loop | `tokenos/agent/runner.py` | Orchestrator-free asyncio loop; truncation guard (one retry at lower effort, cost counted) |
| LLM adapters | `tokenos/llm/` | `mock` (deterministic, offline) and `gpt-*` via the OpenAI Responses API |
| MCP adapter | `tokenos/mcp_adapter.py` | Only module that imports the MCP SDK (2026-07-28 spec, SDK v2) |
| Sandbox | `tokenos/envs/commerce/` | Seeded state, 16 tools, MCP server, 47 tasks with state-based checkers |
| Storage | `tokenos/storage/db.py` | Postgres (or SQLite locally); runs, per-call usage with component breakdown, events, artifacts |

## Quick start

### Option A: local, no services (SQLite, in-process runs)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock -r requirements-dev.lock && pip install --no-deps -e .
pytest -q
python -m tokenos.eval.cli --n 47 --model mock          # baseline vs TokenOS, writes results/<label>/
uvicorn apps.api.main:app --reload                      # http://localhost:8000/docs
streamlit run apps/dashboard/app.py                     # http://localhost:8501
```

### Option B: full stack with Docker Compose

```bash
cp .env.example .env            # add TOKENOS_OPENAI_API_KEY for real models
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up --build -d
curl localhost:8000/healthz
curl -X POST localhost:8000/v1/runs -H 'content-type: application/json' \
     -d '{"task_id":"refund-C101","mode":"tokenos"}'
docker compose exec worker python -m tokenos.eval.cli --n 47 --model mock
```

Services: `api` (8000), `worker`, `postgres`, `redis`, `mcp-commerce` (8100, a
long-lived sandbox copy for exploring with any MCP client), `dashboard` (8501).
Benchmark runs use an isolated in-process sandbox per run, so runs never share state.

### Real models

Set `TOKENOS_OPENAI_API_KEY`, then run `pytest tests/test_openai_live.py` once.
It checks the adapter's field names against the live API. After that:

```bash
python -m tokenos.eval.cli --n 47 --model gpt-5.6-luna --repeats 3
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/runs` | Start a run `{task_id, mode: baseline\|tokenos, model?, budget?: {per_call_cap, per_task_budget}}` → 202 |
| `GET` | `/v1/runs/{id}` | Status, success, token totals (input / cached / output / reasoning), billed cost, reproducibility fields |
| `GET` | `/v1/runs/{id}/events` | Per-call usage with component breakdown, plus controller and tool events |
| `GET` | `/v1/tasks` | Benchmark task list |
| `GET` | `/healthz` | Database and Redis checks |

## v0.1 results (mock LLM, harness check only)

All 47 tasks, one repeat, success judged by database state:

| Mode | Success | Tokens / success | Cost / success | Cache-hit ratio | Tool recall |
|---|---|---|---|---|---|
| baseline | 47/47 | 10,161 | $0.00209 | 71% | 1.00 |
| tokenos | 47/47 | 5,228 | $0.00107 | 50% | 1.00 |

**These numbers come from a deterministic mock model and prove only that the
pipeline and accounting work.** They are not research results. Two things are
worth noticing even here:

- TokenOS halves tokens per success.
- Its cache-hit ratio is *lower*, because shorter prompts cross the provider's
  1,024-token caching threshold later. This is the cache-economics effect v0.7
  will model directly.

## Design decisions in force from v0.1

1. **Two budgets.** Per-call input cap (`per_call_cap`) and per-task cumulative
   budget (`per_task_budget`). The ledger uses provider usage, not estimates.
2. **Reasoning is an effort setting.** Each policy sets low, medium or high
   effort; output is reserved as an effort-dependent reasoning reserve plus an
   answer reserve. A truncated response is retried once at lower effort with a
   larger cap, and the retry is billed.
3. **Per-component budgets.** Items are ranked only within their own component;
   scores from different components are never compared.
4. **Cache-ordered prompts.** Usage is stored as input, cached, uncached, output
   and reasoning tokens, with billed cost computed separately.
5. **Raw artifacts are never deleted.** Context holds compacted facts plus
   `_evidence_ref`.
6. **Interfaces.** Managers are Protocols. The LLM and MCP adapters isolate
   providers and the SDK.
7. **Reproducibility.** Every run stores model, controller version, benchmark
   version and git commit. Every call stores its prompt-prefix hash and raw usage.

## Known gaps and UNVERIFIED items

- **UNVERIFIED:** the OpenAI adapter's field names against GPT-5.6 specifically.
  Run `tests/test_openai_live.py`.
- **UNVERIFIED:** the `pgvector/pgvector:pg18` image tag. The fallback is noted
  in `docker-compose.yml`.
- **Not verified here:** `docker build`. CI builds the image on every push; the
  workspace this was written in had no Docker daemon. `docker compose config`
  validates.
- Token *planning* uses a ~4 characters/token heuristic. Accounting always uses
  provider usage, and `Ledger.estimate_error()` reports the gap.
- The controller decides once per task (TODO(v0.4): re-budgeting during the run).
- Tool retrieval is BM25 only (TODO(v0.2): dense, hybrid, dependency bundling).
- No confirmation gate for destructive tools yet. The sandbox makes this safe
  for now (TODO(v0.6)).
- Prompt-injection tests, PII redaction and Prometheus metrics are TODO(v0.6).

## Roadmap

| Release | Scope |
|---|---|
| v0.2 | CRM and calendar domains; 50/100/250-tool catalogues with distractors; hybrid retrieval; near-duplicate clustering; dependency bundling; compact schemas; pgvector |
| v0.3 | Documents domain and warranty corpus; RAG gate; MMR; neighbour expansion; working memory; trajectory manager |
| v0.4 | Re-budgeting during the run; per-step effort; learned p90 reasoning reserves; controller overhead |
| v0.5 | ToolHop and HotpotQA subsets; once-per-task allocator baseline; dev/test splits; paired bootstrap and McNemar tests; Pareto plots; ablations |
| v0.6 | Redaction, injection tests, confirmation gate, rate limits, idempotency, Prometheus, runbook, Helm |
| v0.7+ | Calibrated P(needed); contextual bandit; cache-break cost in the objective; model routing |
