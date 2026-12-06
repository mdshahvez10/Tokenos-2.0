# Changelog

## v1.1.0: Playground and conversation runtime (2026-12-06)

### Why
The benchmark proves the agent results, but TokenOS is meant as a general runtime. A user
should be able to bring any document, any question and any task and watch the budget being
managed live. Long conversations are where the problem is worst: the context grows every turn,
and both cost and answer quality suffer.

### Added
- **Playground page** (dashboard → Playground):
  - **Chat with any PDF, TXT or MD file**, or with none, on the real model or the offline mock.
    Each question runs through TokenOS and a full-context baseline side by side.
  - **Live charts:** what each turn sends, where each dollar goes, and the last turn's budget,
    plus the decisions TokenOS made.
  - **Batch questions** to play a long conversation in one click, and a CSV download.
  - **A Task mode** for *any* free-form instruction on the tools, with a catalogue of up to
    278 tools.
- **Conversation runtime** (`tokenos/chat/`):
  - **Document loading and chunking**, page-aware.
  - **Hybrid retrieval** (BM25 + embeddings, RRF) over passages and past turns.
  - **A per-turn controller** (`QUICK` / `LOOKUP` / `ANALYTIC` / `+FOLLOW_UP`), setting
    retrieval depth, effort and output reserve.
  - **A session** whose context is **append-only between compactions**, so the provider
    caches it, and is compacted into memory notes, relevant passages and recent turns when a
    budget fills.
- **Free-form agent tasks:** `execute_run(..., task=freeform_task(text))`. There is no
  checker; tool recall is reported as unknown.
- **The mock model answers plain conversations** (extractive stand-ins), and the OpenAI
  adapter sends no `tools` field when there are none.
- **Dashboard pages and layout.** Playground (opens first) and Results. The Playground has:
  - one composer card: a message box with **+** to attach a document, a Chat/Task switch, a
    Long-chat batch, Settings and the model picker;
  - headline tiles, then the charts: a stacked-area context chart with the baseline line,
    where each dollar goes, and the last turn's budget;
  - then the conversation (newest first) and the decision panel.
- **A light/dark switch** at the top right of every page. The choice is kept in the URL; the
  page reloads once and the conversation is kept on the server.
- `pypdf` dependency. Tests for the conversation runtime (95 in all, 2 live ones skip).

### Fixed after the first real Playground session (a 6-page syllabus on Luna)
- "Explain each topic" questions got only the top 8 of 14 passages, so TokenOS's answer stopped
  partway through the syllabus. The fixes:
  - a new **`COVERAGE` policy** for "all / each / every / whole … topics / units / document"
    questions fills the document budget, in reading order;
  - a document that **fits its budget is sent whole** once and then reused from the cache;
  - the controller matches **word stems**, so a typo ("explainn") no longer drops a question to
    `QUICK`.
- **Output ceilings were too tight.** A 1,012-token ceiling cut a follow-up answer twice (and
  billed both calls), and the baseline's 3,448-token ceiling cut its first answer. Ceilings are
  now generous, since unused output costs nothing, and a retry gets at least 9,000 tokens.
- **Compaction is cache-aware: only the per-turn cap triggers it.** Compacting whenever a
  component passed its share threw the provider cache away on a short document, and a real
  6-turn chat used 13% fewer tokens but cost 5% more. Below the cap TokenOS now appends, so a
  short chat costs no more than the baseline. Over long chats and long documents the context
  stays bounded and the savings hold (mock, 18 turns: −63% tokens / −21% cost on ~8k tokens,
  −82% / −45% on ~20k).
- **One reasoning effort per conversation.** OpenAI's caching guide says changing
  `reasoning.effort` rewrites the hidden system instructions and can lose the cached prefix.
  TokenOS used to vary it per question (low / medium), so in short Q&A, where cost is almost all
  input, it paid full price where the baseline was cached. Effort is now chosen once per
  conversation (Settings), and retries keep it too.
- **Whole document when cheaper than retrieval** (first version; replaced by the priced layout
  below). A document up to 60% of the per-turn cap was sent whole and then read from the cache. Retrieval pays full price for each turn's new
  passages and only wins on larger documents. The document now opens the prompt, so its cached
  prefix survives compactions.
- **Token utilization (answer tokens per dollar) is now the objective.** Prices are fixed per
  token, so TokenOS raises the share of each dollar that buys the answer:
  - **Priced document layout:** whole document (cached) against retrieval (new passages at full
    price), quoted once per document so the layout never flips mid-conversation.
  - **Low reasoning effort for TokenOS by default:** hidden reasoning is billed as output but is
    not answer. The baseline keeps the usual medium.
  - **Visible answer tokens are measured separately from reasoning.**

  The Playground shows *Answer tokens per $* and *Where each dollar goes* (new input, cached
  input, hidden reasoning, answer). Over 18 mock turns that is 1.24× more answer per dollar on a
  ~9k-token document and 1.80× on a ~22k-token one; a 37-page document gave 2.4× over 6 turns;
  small documents stay at parity.
- **What is sent stays under the per-turn cap.** The cap check keeps 3% headroom, since the learned
  estimate scale lags the provider's count by a few percent (a turn had reached 8,043 of 8,000).
- **Estimates are corrected per conversation** from the provider's counts (PDF text with tables
  tokenized 25% heavier than estimated), so budget checks hold in real tokens.

### Found while building it
The first conversation design (memory notes rebuilt every turn) used 66% fewer tokens but cost
13% *more* than the baseline. Changing the prompt every turn defeated the provider cache,
which is the v0.1 lesson again. An append-only context with occasional compaction, and input
shares that stay fixed across turns, brought it to −63% tokens and −17% cost on a ~7k-token
document, and −82% / −40% on an ~18k-token one (mock, 20 turns).

## v1.0.0: final project release (2026-12-06)

### Why
The 12-task Luna check after v0.2.2 (`luna-check3`) solved every task but cost 52% more than
the baseline, with only 30% of input cached. Its `cache_plan` events showed a learned schema
multiplier of 0.619, fitted on 400 calls planned with *older* token factors. It shrank
tool-schema estimates a second time (to about 0.37× the raw estimate). The planner then
believed every first prompt was ~520 tokens, so padding never reached the cache minimum, the
shared core never formed, and every run went lean.

### Fixed
- **Calibration learns only from the current controller's calls** (`Store.recent_usage(...,
  controller_version=)`), and a multiplier outside 0.8–1.25 is ignored rather than trusted.
  The static per-part factors are already measured on Luna, so a correction should be small.
- **A missing API key is a stored run error.** It used to escape `execute_run` and leave
  the run row `running`.
- **Only v0.1 rows are relabelled as the lean mode**, identified by their missing catalogue
  size. A v0.2+ TokenOS run that errored before its cache plan is no longer mislabelled.
- **The dashboard and CSVs count errored runs the same way** (as failures). The dashboard
  and report show a banner with the commonest error.
- Reports and charts no longer fail or warn when a mode has zero cost or zero successes.
- Stale docstrings: a three-layout planner, retrieval with name coverage, and the OpenAI
  adapter verified on Luna.

### Added
- **One statistics module** (`tokenos/eval/stats.py`). The paired cost change and its
  task-level bootstrap CI, and McNemar's test, are computed once. The terminal,
  `summary.csv`, the report and the dashboard now show identical intervals (they could
  differ by about a point before).
- **The eval stops early** when 5 runs in a row end with an error, and prints the error
  (e.g. an expired key), instead of producing 0/N after an hour. `runs.csv` gains an
  `error` column.
- **`calls.csv`**: every LLM call's planned tokens per prompt part against the provider's
  counts, written next to `runs.csv`.
- **Token estimates tab and chart.** Planned against provider-counted input tokens for every
  call, with the 1,024-token line and the median error per mode (log axes when the baseline
  is much larger). It is also in `report.html`.
- **Run explorer decisions.** Policy, effort, cache layout, tool recall, the tools sent,
  bundles, suppressed near-duplicates and the cache plan's prices. The per-call chart now
  overlays the provider's input and cached tokens on the planned bars, and reads
  `calls.csv` as well as the database.
- **`python -m tokenos.demo`**: one task, baseline against TokenOS, explained decision by
  decision and call by call, for live demos (`--warm N` warms the shared core first).
- **`python -m tokenos.eval.report <dir> --markdown`**: the results table in Markdown. CI
  posts it to the run page.
- **Docs:** README rewritten as the project write-up; `docs/EVALUATION.md` (method,
  metrics, statistics, threats to validity); `docs/DEMO.md` (presentation script and
  likely questions).
- `results/v1.0-mock-sweep`: the full mock sweep on this version (same numbers as v0.2.2:
  −22%, −35%, −48% and −70% at 25, 50, 100 and 250 tools).
- 12 new tests (71 in all; 2 live tests are skipped without an API key).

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
