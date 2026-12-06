# TokenOS

**A budget-aware runtime for LLM agents.** For every LLM call, TokenOS decides which tools
the model sees, how much history it keeps and how much reasoning effort it uses. It also
decides how to lay the prompt out so the provider's prompt cache pays off. Every token and
every dollar is recorded against the provider's own usage report.

Final-year B.Tech (AIML) major project · **v1.0.0** · [CHANGELOG](CHANGELOG.md) ·
[Evaluation method](docs/EVALUATION.md) · [Demo script](docs/DEMO.md)

---

## The problem

A tool-using agent normally sends the definition of *every* tool on *every* call. With 25
tools that is a few thousand tokens per call; with 250 tools it is ~17,000. Cost grows with
the size of the tool catalogue, not with the difficulty of the task.

The obvious fix is to send only the tools the task needs. Our first real-model run showed
it is not enough:

| GPT-5.6 Luna, 47 tasks × 3 repeats, 16 tools (`results/luna-v0.1`) | Baseline | TokenOS v0.1 |
|---|---|---|
| Success | 141/141 | 141/141 |
| Tokens per success | 6,014 | 3,465 (**−42%**) |
| Cost per success | 613 µ$ | 731 µ$ (**+19%**) |
| Share of input served from cache | 69% | 17% |

**Fewer tokens cost more.** OpenAI caches a prompt prefix only once it reaches 1,024
tokens, and then bills it at 10% of the normal price. The lean prompts (735–978 tokens)
stayed under that line, so 62% of TokenOS runs got no caching at all. The baseline's large
prompts did get cached.

TokenOS v1.0 therefore optimises **cost, not tokens**. It retrieves the tools a task needs
and then prices three prompt layouts in the provider's real tokens: lean, padded past the
cache minimum, or a shared opening reused by every run. It picks the cheapest of the three.

## Results

### Harness check: mock model calibrated to Luna (`results/v1.0-mock-sweep`)

67 tasks, all solved by every mode. Cost per 1,000 successful tasks, and the paired change
against the baseline with a task-level bootstrap 95% CI:

| Tools | Baseline | TokenOS lean (v0.1 behaviour) | **TokenOS cache-aware** | Cache hit (cache-aware) |
|---|---|---|---|---|
| 25 | $0.562 | $0.782 · +39% [+33, +46] | **$0.437 · −22% [−26, −18]** | 90% |
| 50 | $0.665 | $0.765 · +15% [+10, +21] | **$0.435 · −35% [−38, −31]** | 91% |
| 100 | $0.862 | $0.765 · −11% [−16, −7] | **$0.450 · −48% [−51, −45]** | 89% |
| 250 | $1.449 | $0.772 · −47% [−50, −44] | **$0.441 · −70% [−72, −67]** | 90% |

The mock reproduces Luna's token counts per prompt part and its cache rule. It also
reproduces the real v0.1 finding: the lean layout is more expensive at small catalogues.
Cache-aware TokenOS costs about the same at every catalogue size. **These are simulator
numbers. The real-model run below is the result to report.**

### What the real-model checks taught us

| Check | Finding | What changed |
|---|---|---|
| `luna-v0.1` (282 runs) | −42% tokens but +19% cost: prompts under the 1,024-token cache minimum | Cache planner (v0.2) |
| `luna-check` (3 tasks) | The planner thought the first prompt was ~1,120 tokens; Luna counted ~905. Tool definitions tokenize at 0.79× our estimate and JSON history at 1.68× | Separate token factors for each prompt part, fitted to within 11 tokens (v0.2.2) |
| `luna-check` | The cache rule is exactly as modelled, and runs share cache when the prefix and `prompt_cache_key` match | The shared-core layout (v0.2.2) |
| `luna-check` | One task was ambiguous ("refund the oldest order if eligible") | Task reworded |
| `luna-check3` (12 tasks) | Success 12/12, but **+52% cost** and only 30% cache. The learned calibration had been fitted on 400 calls planned with *older* factors, so it shrank tool-schema estimates twice and every run chose the lean layout | Calibration now learns only from the current version's calls and is bounded to 0.8–1.25 (v1.0) |

### Final real-model experiment (to run)

```bash
docker compose exec worker python -m tokenos.eval.cli --model gpt-5.6-luna \
  --catalog-sizes 25,100,250 --modes baseline,tokenos_lean,tokenos --label luna-v1.0
docker compose exec worker python -m tokenos.eval.report results/luna-v1.0 --markdown
```

That is 603 runs (about an hour) costing roughly $1–2. Paste the Markdown table here.
[docs/EVALUATION.md](docs/EVALUATION.md) lists the questions it answers.

## How it works

```mermaid
flowchart LR
  T[Task] --> CTL[Controller<br/>policy, effort, budgets]
  CTL --> REG[Tool retrieval<br/>BM25 + dense + name, RRF<br/>dedupe, dependency bundles]
  REG --> CP[Cache planner<br/>lean / fill / core,<br/>priced in real tokens]
  CAL[Calibration<br/>learned from logged calls] --> CP
  CP --> PC[Prompt compiler<br/>stable prefix first]
  PC --> LLM[LLM<br/>mock or OpenAI Responses]
  LLM -->|tool calls| MCP[MCP servers<br/>commerce, CRM, calendar,<br/>+ up to 253 distractors]
  MCP -->|compacted results| PC
  LLM --> L[Ledger<br/>provider usage, budgets]
  L --> DB[(Postgres)]
  DB --> CAL
  DB --> D[Dashboard and reports]
```

One run, step by step:

1. **Controller** (`tokenos/controller.py`). Reads transparent task features (action
   verbs, emails, IDs, people's names) and picks a policy: `DIRECT`, `TOOL_LIGHT` or
   `MULTI_STEP`. The policy sets the per-component token budgets, the tool top-k and
   the reasoning **effort**.
2. **Tool retrieval** (`tokenos/tools/registry.py`). Fuses BM25, embedding similarity
   and tool-name coverage with Reciprocal Rank Fusion. It keeps one tool per cluster of
   near-duplicates, and bundles each tool with the read-only tools that produce the IDs
   it needs (`refund_order` needs `eligibility_token`, so `check_refund_eligibility`
   comes too).
3. **Cache planner** (`tokenos/cache.py`). Prices three layouts with the billing
   table, in the provider's real tokens, and takes the cheapest:
   - **lean**: just the retrieved tools.
   - **fill**: the same tools plus the next-best-ranked ones, until the first prompt
     passes 1,024 + 128 tokens.
   - **core**: the tools retrieval picks most often, in a fixed order, as an opening
     that is identical for every run. Other runs keep it warm, so even call 1 is cached.
4. **Token estimates** (`tokenos/tokens.py`, `tokenos/calibration.py`). Separate factors
   per prompt part, measured on Luna: text 0.765×, tool schemas 0.604× and history
   1.284× the raw 4-characters-per-token estimate. A least-squares refit from logged
   calls corrects them, using only calls made by the current version.
5. **Prompt compiler** (`tokenos/compiler.py`). Orders the prompt system → tools →
   task → history, so the prefix stays cacheable. It externalises old tool results when
   history exceeds its budget; the raw results stay in the artifact store.
6. **Ledger** (`tokenos/ledger.py`). Enforces a per-call cap and a per-task budget, and
   records the provider's reported usage (never the estimates).

### Modes compared

| Mode | Tools | Tool results | Cache planner |
|---|---|---|---|
| `baseline` | every tool, raw MCP schemas | raw | none; not bound by TokenOS budgets |
| `tokenos_lean` | retrieval + bundles, cleaned schemas | compacted, with evidence refs | off (the v0.1 behaviour, kept as an ablation) |
| `tokenos` | same | same | on |

### The benchmark

- **Domains:** commerce (16 tools), CRM (5) and calendar (4) on three MCP servers.
- **Distractors:** up to 253 more tools on a fourth server. These are 13 near-duplicates
  with different effects (e.g. `refund_payment` refunds at the gateway without updating
  the order) and 240 plausible tools from 12 other business domains.
- **Tasks:** 67 tasks across 10 intents, including the cross-domain "cancel the order and
  book a follow-up call".
- **Success checking:** by **state diff**, not by reading the answer. Every task has a
  checker that compares the sandbox before and after, and calling a write distractor
  fails the task.

## Quick start

### Local, no services (SQLite, in-process)

```bash
python3.13 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.lock -r requirements-dev.lock && pip install --no-deps -e .
pytest -q                                                   # 71 tests, offline (2 live ones skip)
python -m tokenos.demo                                      # one task, baseline vs TokenOS, explained
python -m tokenos.eval.cli --catalog-sizes 25,250 --modes baseline,tokenos_lean,tokenos
streamlit run apps/dashboard/app.py                         # http://localhost:8501
```

### Full stack with Docker Compose

```bash
cp .env.example .env                       # add TOKENOS_OPENAI_API_KEY for real-model runs
docker compose up --build -d
curl localhost:8000/healthz
docker compose exec worker python -m tokenos.demo --catalog-size 250
```

The services are `api` (8000), `worker`, `postgres`, `redis`, `mcp-sandbox` (8100) and
`dashboard` (8501). `./results` is mounted into the containers, so evaluation output
appears on your machine. Databases from older versions are migrated automatically.

## Seeing the results

- **Dashboard** (`localhost:8501`). Pick an evaluation; every chart summarises all its
  runs. The tabs:
  - **Overview:** cost and tokens against catalogue size, with CIs.
  - **Cost breakdown:** uncached, cached and output cost.
  - **By task type:** a heatmap of cost change against the baseline.
  - **Cache and tools:** cache-hit share and tools sent per call.
  - **Token estimates:** planned against provider-counted tokens for every call.
  - **Run explorer:** what TokenOS decided for one run, and each call's tokens and cost.

  A banner appears if any runs ended with an error.
- **Evaluation folder** `results/<label>/`:
  - `runs.csv`: one row per run.
  - `calls.csv`: one row per LLM call.
  - `summary.csv`: per mode and size, with the CIs and the McNemar test.
  - `report.html`: the charts in one file; add `--offline` to embed plotly.
- **Markdown table** for a thesis or slides: `python -m tokenos.eval.report results/<label> --markdown`.
- **Live demo:** `python -m tokenos.demo --task <id> --catalog-size <n> [--model gpt-5.6-luna] [--warm 12]`.

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/runs` | `{task_id, mode, model?, catalog_size? (25–278), budget?}` → 202 |
| `GET` | `/v1/runs/{id}` | Status, success, usage, cost, cache layout, config |
| `GET` | `/v1/runs/{id}/events` | Per-call usage with planned breakdown; allocation, tool selection, cache plan and tool events |
| `GET` | `/v1/tasks` | Benchmark task list |
| `GET` | `/healthz` | Database and Redis checks, version |

## Design decisions

1. **Cost, not tokens, is the objective.** The planner adds tokens when that is cheaper.
2. **Two budgets.** A per-call input cap and a per-task budget, applied to TokenOS modes.
   The baseline is the unconstrained reference.
3. **Accounting uses provider usage, never estimates.** Estimates are used only for
   planning, and their error is measured on every call.
4. **Reasoning is an effort setting** (low, medium or high), never a token share. A
   truncated response is retried once at lower effort, and the retry is billed.
5. **Per-component budgets.** Items are ranked within their component, and scores from
   different components are never compared.
6. **Raw artifacts are never deleted.** Compaction and externalisation change only
   what goes into the context.
7. **Interfaces isolate the provider and the MCP SDK** (`tokenos/llm/`, `tokenos/mcp_adapter.py`).
8. **Reproducibility.** Every run stores the model, controller and benchmark versions,
   the git commit, catalogue size, cache-key strategy and embedder. Every call stores
   its planned breakdown, prefix hash and raw usage.

## Limitations

- **The headline numbers are from a simulator** until the `luna-v1.0` run is done. The
  mock never calls a distractor, so distractor confusion is measured only on real models.
- **Single provider.** Token factors and the cache rule were measured on GPT-5.6 Luna.
  Terra is assumed to match (UNVERIFIED); other providers need their own factors.
- **The shared core needs history.** It needs about ten prior TokenOS runs before it
  forms, and its price assumes a steady stream of tasks that keeps it warm. A single
  isolated task pays to write the cache.
- **Heuristic controller.** It decides once per task; there is no re-budgeting during
  the run.
- **Hashing embedder by default.** It captures vocabulary, not meaning. The
  near-duplicate threshold (cosine 0.88) is tuned for it, and `TOKENOS_EMBEDDER=openai`
  would need retuning.
- **Synthetic tasks.** The tasks are templated and the sandbox is synthetic. They are
  realistic in structure but not drawn from real user traffic.
- **No production hardening.** There is no authentication on the API, no confirmation
  gate for destructive tools and no prompt-injection tests.

## Future work

- **Learn more from logged usage:** history growth per call, reasoning reserves and
  expected calls per intent, instead of fixed defaults.
- **Re-budget during the run** and set effort per step. Output is now the largest cost
  component.
- **A document domain with RAG**, using pgvector, and a gate that decides when retrieval
  is worth its tokens.
- **Public benchmarks** (ToolHop, HotpotQA subsets), dev/test splits and a learned
  (bandit) controller.
- **Security:** redaction, injection tests, a confirmation gate, rate limits and auth.

## Repository layout

```
tokenos/            runtime: controller, tools/, cache, calibration, compiler, ledger, agent/runner
tokenos/envs/       sandbox state, MCP servers, distractor catalogue, 67 tasks with checkers
tokenos/llm/        mock (Luna-calibrated) and OpenAI Responses adapters
tokenos/eval/       eval CLI, shared statistics, charts, HTML/Markdown report
tokenos/demo.py     one-task explanation for live demos
apps/api, apps/dashboard
tests/              71 tests (2 live tests skipped without an API key)
results/            evaluations: luna-v0.1, luna-check, v1.0-mock-sweep, ...
docs/               EVALUATION.md (method), DEMO.md (presentation script)
```
