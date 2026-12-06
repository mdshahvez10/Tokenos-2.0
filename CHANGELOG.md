# Changelog

## v0.2.2: calibrated to real Luna calls, shared cache core, unambiguous task (2026-11-30)

### Why
On the first real v0.2 check (`luna-check`, 3 tasks), TokenOS failed 1 task and cost
41% more. Per-call usage showed that the planner believed the first prompt was
~1,120 tokens when Luna counted ~905. The prompt never reached the 1,024-token
cache minimum, so caching started only at call 4. The failure was an ambiguous task.

### Changed
- **Per-part token factors** (`tokenos/tokens.py`): text 0.765×, tool schemas
  0.604×, history 1.284× the raw estimate, fitted to the luna-check calls (max error
  11 tokens over 12 calls). The mock counts each part the same way.
- **Learned calibration** (`tokenos/calibration.py`): least-squares refit of the
  schema and history multipliers from logged calls, applied by the cache planner.
  The fit is recorded in every `cache_plan` event.
- **Cache safety margin** raised from 64 to 128 real tokens; growth per call is set
  to 130 real tokens.
- **Shared cache core:** a third layout. The most-often-selected tools (padded in
  catalogue order when needed) go first, sorted by name, as an opening identical for
  every run. The provider cache key is that core's hash, so other runs keep it warm.
  The planner prices lean, fill and core and takes the cheapest. Runs report
  `core_share` and `fill_share`.
- **Task reworded:** "Check whether the oldest delivered order for X is still
  eligible for a refund. Refund that order only if it is eligible; otherwise change
  nothing and say it is not eligible." Benchmark version `sandbox-v0.2.2`.

### Fixed
- Calibration cached a "not enough data" result for a minute, so a burst of runs
  never learned. Only a usable fit is cached now.

### Mock sweep after the change
At 25, 50, 100 and 250 tools, cost against the baseline was −22%, −35%, −48% and
−70% for `tokenos` (all CIs exclude 0), and +39%, +15%, −11% and −47% for
`tokenos_lean`.

## v0.2.1: results dashboard and HTML report (2026-11-30)

### Changed
- **Dashboard rebuilt around the whole evaluation.** It opens on summary tiles and
  charts for every run of an evaluation; no task has to be picked. Its tabs:
  - **Overview:** cost per success and tokens per success against catalogue size,
    with 95% bootstrap CIs. Success-vs-cost appears when success rates differ.
  - **Cost breakdown:** uncached input, cached input and output.
  - **By task type:** a heatmap of cost change against the baseline.
  - **Cache and tools:** cache-hit share and tools sent per call.
  - **Run explorer:** click a row to see that run's calls.
- **Two data sources.** The dashboard reads the database or the `results/*/runs.csv`
  files, so v0.1's real Luna results show without a database. v0.1's `tokenos`
  runs are labelled as the lean mode they were.
- **Shared results folder.** Docker Compose mounts `./results` into the containers,
  so eval output appears on the host and in the dashboard without
  `docker compose cp`.

### Added
- `tokenos/eval/charts.py`: one set of Plotly charts for the dashboard and reports.
  The palette was validated for colour-blind safety in light and dark mode. Colours
  are fixed per mode and per cost component, with direct labels, table views and
  hover tooltips.
- `tokenos/eval/report.py`: `python -m tokenos.eval.report results/<label>` writes a
  single-file `report.html` (add `--offline` to embed plotly.js). The eval CLI now
  writes one after every evaluation.
- A neutral Streamlit accent colour (`.streamlit/config.toml`), so widgets don't
  compete with the chart colours.
- `plotly` added to the runtime lockfile.

## v0.2.0: cache-aware allocation, three domains, 250-tool catalogues (2026-11-30)

### Why
The v0.1 run on GPT-5.6 Luna (`results/luna-v0.1`, 282 runs) showed TokenOS using
42% fewer tokens but costing 19% more than the baseline. All of the extra cost was
uncached input: TokenOS's prompts (735–978 tokens) stayed under OpenAI's
1,024-token caching minimum, so 62% of its runs got no caching at all.

### Added
- **Cache planner** (`tokenos/cache.py`): prices a lean layout against
  filling the stable prefix with the next-best-ranked tools until the first prompt
  passes 1,024 + 64 tokens, and picks the cheaper. Expected calls per policy are
  learned from past runs. The `cache_plan` event records both prices.
- **Prefix-keyed caching** (`TOKENOS_CACHE_KEY_STRATEGY=prefix|run|none`): the
  provider cache key is a hash of system + tools, so runs with the same prefix can
  share a cache. v0.1 behaviour is `run`.
- **`tokenos_lean` mode**: v0.2 without the planner, as an ablation.
- **Calibrated token estimates**: 0.765× the raw estimate for Luna (sd 0.01 over
  31 matched runs). Cache decisions are made in real tokens.
- **Sandbox, three domains**: CRM (5 tools) and calendar (4 tools) join commerce
  (16), each on its own MCP server, with a `MultiServerAdapter`. New intents:
  `open_ticket`, `schedule_callback` and the cross-domain `cancel_and_follow_up`.
  That makes 67 tasks.
- **Distractor catalogue**: 13 near-duplicates with different semantics plus 240
  tools from 12 other domains; `catalog_size` runs from 25 to 278. Calling a write
  distractor fails the task by state diff. Runs count `distractor_calls`.
- **Retrieval**: RRF fusion of BM25, dense similarity (offline `hashing` or
  `openai` embeddings, cached in an `embeddings` table) and tool-name coverage;
  light stemming; near-duplicate suppression; dependency bundling (required
  `*_id` / `*_token` parameters resolved to read-only producer tools, transitively);
  cleaned schemas and compact rendering under budget pressure. Gold-tool recall is
  100% on all 67 tasks at 25, 50, 100 and 250 tools.
- **Eval**: `--catalog-sizes` sweeps; `--intents`; cost per success split into
  uncached input, cached input and output; paired bootstrap 95% CI for the cost
  change against the baseline, and McNemar's exact test for success.
- **Storage**: additive auto-migration, so v0.1 databases keep their data (tested
  on a Postgres database written by v0.1 code); new run columns (`catalog_size`,
  `cache_strategy`, `tools_exposed`, `distractor_calls`, `eval_reason`, `config`).
- **Dashboard**: an evaluation view (cost per success against catalogue size, and
  cost components) plus the per-task waterfall.
- **Repo**: `.gitattributes` (LF line endings); named results are no longer
  ignored; CI smoke at 25 and 100 tools also requires TokenOS to cost less; the
  Docker build record artifact is off.

### Changed
- The mock issues independent lookups in parallel, as Luna did (call counts now
  match the real run on every intent). Its cache rule matches the observed counts
  (1,024 minimum, no 128-token rounding), and its reasoning tokens are closer to
  Luna's.
- The baseline is no longer bound by TokenOS's per-task budget. At 250 tools it was
  failing on our own budget, not on its own behaviour.
- The controller counts people's names as entities, and knows schedule, book, open,
  log, ticket and callback, so these tasks no longer fall to `DIRECT` (no tools).
- The tasks module moved to `tokenos/envs/tasks.py`; the old path re-exports it.
- The MCP service in Compose is now `mcp-sandbox` (all domains, `MCP_CATALOG_SIZE`).

### Fixed
- `refund_oldest` runs reported `eval_reason = "must report ineligibility"` even on
  success; they now report `ok`.

### v0.2 mock sweep (harness check only)
At 25, 50, 100 and 250 tools, cost per success against the baseline was −9%, −27%,
−44% and −69% for `tokenos`, and +35%, +9%, −18% and −54% for `tokenos_lean`. All
CIs exclude 0, and every mode solved 67/67 at every size.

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
