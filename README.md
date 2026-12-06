# TokenOS

A budget-aware runtime for LLM agents. TokenOS decides what goes into each LLM
call: which tools, how much history, how much reasoning effort. It works under an
explicit per-call cap and per-task budget, and it records exactly where every token
and rupee went.

**Status: v0.2.** The sandbox has three domains: commerce, CRM and calendar. It has
25 real MCP tools on 3 servers, plus up to 253 distractor tools on a 4th server, and
67 state-checked tasks across 10 intents. Retrieval combines keyword, embedding and
name-match ranking with dependency bundling. A cache-aware planner decides when it is
cheaper to send *more* tokens. See [CHANGELOG.md](CHANGELOG.md).

## What the v0.1 real-model run taught us

`results/luna-v0.1` holds 282 runs on GPT-5.6 Luna: 47 tasks × 2 modes × 3 repeats,
with 16 tools.

| | Baseline | TokenOS v0.1 |
|---|---|---|
| Success | 141/141 | 141/141 |
| Tokens per success | 6,014 | 3,465 (**−42%**) |
| Cost per success | 613 µ$ | 731 µ$ (**+19%**) |
| Cache-hit ratio | 69% | 17% |

All of the extra cost was uncached input (+192 µ$ per run). OpenAI caches a prompt
prefix only from 1,024 tokens, and TokenOS's prompts averaged 735–978 tokens, so 62%
of its runs got no caching. Fewer tokens does not mean lower cost. v0.2 is built
around that result.

## What the first v0.2 check on Luna taught us (`luna-check`)

Three tasks, one repeat each. Comparing each of the 14 calls' planned tokens with
Luna's counts showed:

- **The cache rule is exactly as modelled.** A call is cached only when the previous
  prompt reached 1,024 tokens. TokenOS's first prompts were really 900–909 tokens,
  not the ~1,120 planned, so caching only started at call 4.
- **Parts of a request tokenize differently.** Function definitions come out at 0.79×
  the estimate and JSON history at 1.68×. A per-part fit predicts all 12 comparable
  calls to within 11 tokens.
- **Runs share cache.** The baseline's very first call was cached across runs (89%),
  so a prefix that is identical from run to run is worth having.
- **One task was ambiguous.** "Refund the oldest order, but only if it is still
  eligible" was read as "refund the oldest *eligible* order". It is reworded.

## v0.2.2 results (mock model calibrated to those calls; harness check only)

`python -m tokenos.eval.cli --catalog-sizes 25,50,100,250 --modes baseline,tokenos_lean,tokenos`
gives the following for 67 tasks, all 67/67 successful. Cost per success is in µ$;
the change is versus the baseline with a paired-bootstrap 95% CI.

| Tools | Baseline | `tokenos_lean` (v0.1 behaviour) | `tokenos` (cache-aware, shared core) |
|---|---|---|---|
| 25 | 562 | 782, +39% [+33, +46] | **437, −22% [−27, −18]** |
| 50 | 665 | 765, +15% [+9, +20] | **435, −35% [−38, −31]** |
| 100 | 862 | 765, −11% [−16, −7] | **450, −48% [−51, −45]** |
| 250 | 1,449 | 772, −47% [−50, −44] | **441, −70% [−72, −67]** |

The mock now reproduces Luna's per-part token counts and cache rule. The lean
layout reproduces the real v0.1 finding (more expensive at small catalogues).
Cache-aware TokenOS is cheaper at every size because of its **shared core**: the
tools retrieval chooses most often, in a fixed order, form an opening that every
run shares, so even the first call of a run is usually cached (89–91% cache hit,
against 21–23% for lean). **Only a real model run can confirm these numbers.**

## Architecture

```mermaid
flowchart LR
  C[Client / eval CLI] -->|POST /v1/runs| API[FastAPI]
  API -->|enqueue| Q[(Redis)]
  Q --> W[Worker]
  W --> R[Run loop]
  R --> CTL[Controller<br/>policy templates]
  R --> TM[Tool registry<br/>BM25 + dense + name RRF<br/>dedupe, dependency bundles]
  R --> CP[Cache planner<br/>lean vs fill-to-threshold]
  R --> PC[Prompt compiler<br/>stable prefix first]
  PC --> LLM[LLM adapter<br/>mock or OpenAI Responses]
  LLM -->|tool calls| MCP[Multi-server MCP adapter, SDK v2]
  MCP --> S1[commerce] & S2[crm] & S3[calendar] & S4[ops distractors]
  R --> L[Ledger<br/>per-call cap + task budget]
  R --> DB[(Postgres: runs, usage_events,<br/>run_events, artifacts, embeddings)]
  DB --> D[Streamlit dashboard]
```

| Module | File | What it does |
|---|---|---|
| Controller | `tokenos/controller.py` | Picks a policy template from task features (verbs, emails, IDs, people's names); sets component budgets, tool top-k and reasoning **effort** |
| Tool registry | `tokenos/tools/registry.py` | Fuses BM25, dense similarity and tool-name coverage with RRF; suppresses near-duplicates; bundles each tool with read-only tools that produce its required IDs; renders compactly only when over budget |
| Embeddings | `tokenos/tools/embeddings.py` | `hashing` (offline, deterministic) or `openai` (text-embedding-3-small); vectors cached in the `embeddings` table |
| Schema rendering | `tokenos/tools/render.py` | `raw` for the baseline; `full` drops JSON-Schema `title` noise; `compact` keeps the first sentence of the description |
| Cache planner | `tokenos/cache.py` | Prices three layouts in real tokens and picks the cheapest: *lean*; *fill* (pad with the next-best tools past 1,024 + 128); *core* (a shared opening of the most-selected tools in a fixed order, cached across runs). Expected calls are learned from past runs |
| Tokens | `tokenos/tokens.py` | Estimates calibrated per model *and per prompt part* (Luna: text 0.765×, tool schemas 0.604×, history 1.284× the raw estimate) |
| Calibration | `tokenos/calibration.py` | Refits those per-part factors from logged calls (planned breakdown against provider counts) |
| Prompt compiler | `tokenos/compiler.py` | System → tools (append-only) → task → trajectory, for prefix caching; the prefix hash keys the provider cache |
| Ledger | `tokenos/ledger.py` | Per-task budget; reconciles against provider usage after every call |
| Run loop | `tokenos/agent/runner.py` | `baseline`, `tokenos_lean`, `tokenos`; truncation guard; counts distractor calls |
| MCP | `tokenos/mcp_adapter.py` | SDK v2 client; `MultiServerAdapter` routes calls across servers by tool name |
| Sandbox | `tokenos/envs/` | `sandbox.py` (state and real tools), `catalog.py` (servers and distractors), `tasks.py` (67 tasks with state-diff checkers) |
| Storage | `tokenos/storage/db.py` | Postgres or SQLite; **additive auto-migration** keeps v0.1 databases working |
| Eval | `tokenos/eval/cli.py` | Catalogue sweeps; cost split into uncached, cached and output; paired bootstrap CI and McNemar test against the baseline; writes `report.html` |
| Charts and report | `tokenos/eval/charts.py`, `report.py` | One set of Plotly charts for the dashboard and for single-file HTML reports |

### Modes

| Mode | Tools | Results | Cache planner |
|---|---|---|---|
| `baseline` | every tool, raw MCP schemas | raw | none; not bound by TokenOS budgets |
| `tokenos_lean` | retrieval + bundles, cleaned schemas | compacted, evidence refs | off (the v0.1 behaviour, kept as an ablation) |
| `tokenos` | same | same | on |

All modes use the same `TOKENOS_CACHE_KEY_STRATEGY` (default `prefix`), so the
ablation changes only the planner.

### Distractors

The distractors are of two kinds, added in a fixed order:

- **Near-duplicates of real tools that do something else.** Examples:
  `refund_payment` refunds at the gateway and doesn't touch the order;
  `apply_discount_code` only affects *future* orders; `schedule_reminder` is private
  to the agent. Calling one changes records that the task's checker doesn't allow,
  so the run fails.
- **Plausible tools from 12 other business domains.** Reads return empty results and
  writes record a side effect, which is also a failure.

## Quick start

### Local, no services (SQLite, in-process runs)

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock -r requirements-dev.lock && pip install --no-deps -e .
pytest -q
python -m tokenos.eval.cli --catalog-sizes 25,250 --modes baseline,tokenos_lean,tokenos
uvicorn apps.api.main:app --reload       # http://localhost:8000/docs
streamlit run apps/dashboard/app.py      # http://localhost:8501
```

### Full stack with Docker Compose

```bash
cp .env.example .env
GIT_COMMIT=$(git rev-parse --short HEAD) docker compose up --build -d
curl localhost:8000/healthz
curl -X POST localhost:8000/v1/runs -H 'content-type: application/json' \
     -d '{"task_id":"cancel-follow-C101","mode":"tokenos","catalog_size":250}'
```

The services are `api` (8000), `worker`, `postgres`, `redis`, `mcp-sandbox` (8100;
`MCP_CATALOG_SIZE` sets its tool count) and `dashboard` (8501). A v0.1 database is
migrated automatically on first start.

## Seeing the results

- **Dashboard** (`localhost:8501`, or `streamlit run apps/dashboard/app.py`): pick an
  evaluation and every chart summarises all its runs, with no task to choose. The
  Overview tab has cost and tokens against catalogue size with 95% CIs. The other
  tabs show where the money goes, a heatmap by task type, cache and tool counts, and
  a run explorer (click a row) for single runs. Its source is either the database or
  the `results/` folder.
- **HTML report**: every eval writes `results/<label>/report.html`, the same charts
  in one file for sharing or a viva. Run `python -m tokenos.eval.report results/<label> --offline`
  for a copy that opens without internet.

## The next real experiment (v0.2 on Luna)

```bash
docker compose exec worker python -m tokenos.eval.cli --model gpt-5.6-luna \
  --catalog-sizes 25,100,250 --modes baseline,tokenos_lean,tokenos --repeats 1 --label luna-v0.2
```

Results appear in `./results/luna-v0.2/` on your machine, because Compose mounts
the folder: `runs.csv`, `summary.csv` and `report.html`.

That is 603 runs, about an hour at ~6 seconds each. The estimated cost is $1–2, dominated by the 250-tool baseline at
about 17k tokens of schemas per call. Run `--repeats 3` once the first pass looks
right. Results to compare:

1. Does `tokenos` beat `baseline` on cost at 25 tools on a real model, which v0.1 did not?
2. Does `tokenos_lean` reproduce v0.1's +19%?
3. Does any mode call a distractor, and does that cost it success?
4. With `prefix` cache keys, how much do runs reuse each other's cache? Compare
   `cache_hit_ratio` with v0.1's 69% and 17%.

For semantic retrieval on the real run, set `TOKENOS_EMBEDDER=openai`. Embedding the
250-tool catalogue once costs a fraction of a cent.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/runs` | `{task_id, mode, model?, catalog_size? (25-278), budget?}` → 202 |
| `GET` | `/v1/runs/{id}` | Status, success, usage (input/cached/output/reasoning), cost, cache strategy, config |
| `GET` | `/v1/runs/{id}/events` | Per-call usage with component breakdown; allocation, tool selection, cache plan and tool events |
| `GET` | `/v1/tasks` | Benchmark task list |
| `GET` | `/healthz` | Database and Redis checks |

## Design decisions in force

1. **Two budgets.** A per-call input cap and a per-task cumulative budget, both
   applied to TokenOS modes; the baseline is the unconstrained reference. The ledger
   uses provider usage, never estimates.
2. **Reasoning is an effort setting** (low, medium or high). It is never a token
   share. A truncated response is retried once at lower effort, and the retry is
   billed.
3. **Per-component budgets.** Items are ranked within their component, and scores
   from different components are never compared.
4. **Cost, not tokens, is the objective.** The cache planner may add tokens when
   that is cheaper.
5. **Raw artifacts are never deleted.**
6. **Interfaces isolate providers and the MCP SDK.**
7. **Reproducibility.** Every run stores the model, controller version, benchmark
   version, git commit, catalogue size, cache-key strategy and embedder. Every call
   stores its prefix hash and raw usage.

## Known gaps and UNVERIFIED items

- **Verified (luna-check):** OpenAI shares cache across runs with the same prefix
  and `prompt_cache_key`.
- **UNVERIFIED:** the availability of `text-embedding-3-small`. Run
  `pytest tests/test_openai_live.py`.
- **UNVERIFIED:** whether Terra shares Luna's token factor (0.765).
- The shared core needs about ten prior TokenOS runs before it forms. Until then the
  planner uses per-task fill, and `--no-store` runs never form a core.
- The planner learns expected calls per policy from stored runs. With no history it
  uses defaults (4 for `TOOL_LIGHT`, 5 for `MULTI_STEP`). In the mock, that gave −4%
  at 25 tools instead of −9%.
- The cache planner's growth per step (110 tokens) is a fixed default.
  TODO(v0.4): learn it from `usage_events`.
- The mock never calls distractors, so distractor confusion is measured only on
  real models.
- The near-duplicate threshold (cosine 0.88) is tuned for the hashing embedder. With
  OpenAI embeddings it needs recalibrating on the catalogue.
- The controller still decides once per task. Re-budgeting during the run is v0.4.
- pgvector is not used yet: at 278 tools in-memory search is instant. The v0.3
  document corpus is where an index pays off.
- No confirmation gate for destructive tools, and no injection tests yet (v0.6).

## Roadmap

| Release | Scope |
|---|---|
| v0.3 | Documents domain and warranty corpus (pgvector); RAG gate; MMR; working memory; trajectory manager |
| v0.4 | Re-budgeting during the run; per-step effort; learned reasoning reserves and growth; output-token control (output is now the largest cost component) |
| v0.5 | ToolHop and HotpotQA subsets; once-per-task bandit baseline; dev/test splits; Pareto plots; ablation runner |
| v0.6 | Redaction, injection tests, confirmation gate, rate limits, idempotency, Prometheus, runbook, Helm |
| v0.7+ | Calibrated P(needed); contextual bandit; model routing |
