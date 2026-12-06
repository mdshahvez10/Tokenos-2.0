# TokenOS

**A budget-aware runtime for LLM agents and long conversations.** TokenOS does not invent a
new optimisation for each part of a prompt. It binds existing techniques together under one
runtime that manages the token budget live. The techniques are tool retrieval, RAG,
conversation memory, result compaction, effort control and prompt caching.

For every LLM call, TokenOS decides:
- which tools and passages the model sees;
- how much history it keeps, and in what form;
- how much reasoning effort it uses;
- how to lay the prompt out so the provider's cache pays off.

Every token and every dollar is recorded against the provider's own usage report.

Final-year B.Tech (AIML) major project · **v1.1.0** · [CHANGELOG](CHANGELOG.md) ·
[Evaluation method](docs/EVALUATION.md) · [Demo script](docs/DEMO.md)

---

## The problem

A tool-using agent normally sends the definition of *every* tool on *every* call. With 25
tools that is about 2,000 tokens per call; with 250 tools it is about 13,000. Cost grows with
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

### Final experiment: GPT-5.6 Luna (`results/luna-v1.0`)

67 tasks × 3 catalogue sizes × 3 modes = 603 real-model runs. **Every run succeeded (603/603).**
Cost per 1,000 successful tasks, and the paired change against the baseline with a
task-level bootstrap 95% CI:

| Tools | Baseline | TokenOS lean (no cache planner) | **TokenOS cache-aware** |
|---|---|---|---|
| 25 | $0.428 · 7,521 tok · 92% cached | $0.714 · **+67%** [+60, +75] · 26% cached | **$0.424 · −1% [−7, +6]** · 5,289 tok · 83% cached |
| 100 | $0.705 · 20,833 tok · 97% cached | $0.703 · −0% [−5, +4] · 23% cached | **$0.535 · −24% [−29, −19]** · 5,836 tok · 75% cached |
| 250 | $1.265 · 47,680 tok · 98% cached | $0.704 · −44% [−48, −42] · 23% cached | **$0.568 · −55% [−59, −52]** · 5,805 tok · 72% cached |

(tok = tokens per successful task.)

- **Sending fewer tools is not enough.** Without the cache planner, TokenOS costs 67% more
  than the baseline at 25 tools. Its prompts stay under the 1,024-token cache minimum,
  which is the v0.1 finding at larger scale.
- **The cache planner removes that penalty.** At 25 tools, cache-aware TokenOS costs the
  same as the baseline (the CI includes zero) while sending 30% fewer tokens.
- **The saving grows with the catalogue:** 24% cheaper at 100 tools and 55% at 250.
  Success is unchanged throughout.
- **The real cache share is lower than simulated:** 72–83% on Luna against ~90% in the
  mock. That is why the real savings are smaller than the mock's (−22%, −48% and −70%).
  The shared core is not always warm in the provider's cache.

### Harness check: mock model calibrated to Luna (`results/v1.0-mock-sweep`)

| Tools | Baseline | TokenOS lean | TokenOS cache-aware |
|---|---|---|---|
| 25 | $0.562 | $0.782 · +39% [+33, +46] | $0.437 · −22% [−26, −18] |
| 50 | $0.665 | $0.765 · +15% [+10, +21] | $0.435 · −35% [−38, −31] |
| 100 | $0.862 | $0.765 · −11% [−16, −7] | $0.450 · −48% [−51, −45] |
| 250 | $1.449 | $0.772 · −47% [−50, −44] | $0.441 · −70% [−72, −67] |

The mock reproduces the *direction* of every real result (lean is worse at small
catalogues; cache-aware is best everywhere). It overstates the size of the saving because
its cache never misses.

### What the real-model checks taught us

| Check | Finding | What changed |
|---|---|---|
| `luna-v0.1` (282 runs) | −42% tokens but +19% cost: prompts under the 1,024-token cache minimum | Cache planner (v0.2) |
| `luna-check` (3 tasks) | The planner thought the first prompt was ~1,120 tokens; Luna counted ~905. Tool definitions tokenize at 0.79× our estimate and JSON history at 1.68× | Separate token factors for each prompt part, fitted to within 11 tokens (v0.2.2) |
| `luna-check` | The cache rule is exactly as modelled, and runs share cache when the prefix and `prompt_cache_key` match | The shared-core layout (v0.2.2) |
| `luna-check` | One task was ambiguous ("refund the oldest order if eligible") | Task reworded |
| `luna-check3` (12 tasks) | Success 12/12, but **+52% cost** and only 30% cache. The learned calibration had been fitted on 400 calls planned with *older* factors, so it shrank tool-schema estimates twice and every run chose the lean layout | Calibration now learns only from the current version's calls and is bounded to 0.8–1.25 (v1.0) |
| `luna-v1.0` (603 runs) | Cost parity at 25 tools, −24% at 100, −55% at 250, all tasks solved. Real cache share is 72–83%, against ~90% simulated | Future work: keep the shared core warm, and model cache misses in the planner |

### Reproduce

```bash
docker compose exec worker python -m tokenos.eval.cli --model gpt-5.6-luna \
  --catalog-sizes 25,100,250 --modes baseline,tokenos_lean,tokenos --label luna-v1.0
docker compose exec worker python -m tokenos.eval.report results/luna-v1.0 --markdown
```

## The Playground: any document, any task, live

Open the dashboard (`localhost:8501`); the Playground is the first page.
- **Message box:** **+** attaches **any PDF, TXT or Markdown file**, and the model picker sits
  inside the box.
- **Chat | Task pills** under the box: ask about the document, or give **any instruction** to the
  tools.
- **Long chat** plays a list of questions in one go. **Settings** holds the per-turn cap,
  TokenOS's reasoning effort and *New conversation*.
- A switch at the top right toggles light and dark.

Every message runs through TokenOS and through a full-context baseline on the same model, side
by side. The page then shows:
- **Tiles:** input tokens, input cost and total cost against the baseline, **answer tokens per
  $**, and the context sent this turn.
- **Charts:** *What each turn sends* (TokenOS stacked by component, against the baseline's whole
  context), *Where each dollar goes* (new input, cached input, hidden reasoning, answer) and *Last
  turn's budget*.
- **The two answers side by side**, and what TokenOS decided.

**Why it matters: long conversations.** A normal chat sends the whole document and every
previous turn again on every turn. Context grows without limit, and model quality falls as
input grows: models use the middle of long contexts poorly ("Lost in the Middle", Liu et al.,
TACL 2024), and reliability drops with input length even on simple tasks ("Context Rot",
Chroma, 2025). TokenOS keeps every turn inside a fixed budget, however long the conversation
runs.

**The objective is token utilization: answer tokens per dollar.** Every token has a fixed
price, and an output token costs 6× an input token, so an answer token can't be made cheaper.
TokenOS spends less on context and on hidden reasoning, so more of every dollar buys the answer.

**How TokenOS runs a conversation** (`tokenos/chat/`):

| Technique bound in | What TokenOS does with it |
|---|---|
| **Priced document layout** | Once per document, it prices sending the **whole document** (paid once, then read from the cache at 10% of the price) against **retrieval** (each turn's new passages at full price), and keeps the cheaper layout for the whole conversation. Small documents go whole; long ones use retrieval |
| **Per-turn controller** | Classifies each question (`QUICK`, `LOOKUP`, `ANALYTIC`, `COVERAGE`, `+FOLLOW_UP`) and sets how many new passages to fetch and the output reserve. `COVERAGE` ("explain every topic") fills the document budget in reading order. Input shares stay fixed, so the layout never changes just because the question type did |
| **RAG** (BM25 + embeddings, RRF) | Fetches only passages that are relevant and *not already in context* |
| **Context memory** | Keeps the newest turns word for word. Older turns become short extractive notes, with relevant ones first, at no extra LLM cost |
| **Prompt caching** | The context is **append-only**: each turn adds its new passages and its question to the end, so the whole previous prompt is reused from the cache. The document opens the prompt, so its cache survives compactions |
| **Cache-aware compaction** | Only when the per-turn cap would be exceeded does TokenOS rebuild the context: the document or the passages this question needs, memory notes, and the newest turns. Below the cap, compacting would cost more than the cache it throws away |
| **Reasoning effort** | Chosen once per conversation (TokenOS defaults to low; the baseline uses medium). Hidden reasoning is billed as output but isn't answer, and changing effort mid-conversation would lose the cache |
| **Runtime calibration** | Corrects its token estimates from the provider's counts as the chat goes, so budgets hold in real tokens |

Simulation with the mock model from `tests/test_chat.py`, 18 turns with long answers:

| Document | Layout chosen | Input tokens | Total cost | Answer tokens per $ | Largest TokenOS turn | Baseline's last turn |
|---|---|---|---|---|---|---|
| ~1.5k tokens | whole | 0% | 0% | 1.00× | 7.4k | 7.4k |
| ~9k tokens | retrieval | −66% | −24% | **1.24×** | 7.7k | 15.6k |
| ~22k tokens | retrieval | −84% | −48% | **1.80×** | 7.5k | 28.7k |

The pattern matches the tool benchmark: the gain grows with the size of the context. With a
short document the baseline's unchanging prompt is small and cached, so there is nothing to
save, and TokenOS matches it. The mock gives both sides the same reasoning-token count, so on a
real model TokenOS's low effort should add to these figures.

Two cache rules from OpenAI's prompt-caching guide shape the design:
- **Changing `reasoning.effort` rewrites the hidden system instructions** and can lose the
  cached prefix.
- **GPT-5.6 keeps a cache for 30 minutes after its last use** by default, so a normal chat stays
  warm.

**Reading a single turn.** The two answers are written separately, so their lengths differ by
chance, and output costs 6× input. Total cost can therefore swing either way on one turn. Judge
TokenOS by input cost, answer tokens per $, and the trend over the conversation.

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
pytest -q                                                   # 95 tests, offline (2 live ones skip)
python -m tokenos.demo                                      # one task, baseline vs TokenOS, explained
python -m tokenos.eval.cli --catalog-sizes 25,250 --modes baseline,tokenos_lean,tokenos
streamlit run apps/dashboard/app.py                         # http://localhost:8501 (Results, Playground)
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

- **The real cache share is below the simulated one** (72–83% against ~90%), so the planner's
  expected savings are optimistic. It assumes the shared core is always warm. The mock never
  calls a distractor, so distractor confusion is measured only on real models.
- **No saving at small catalogues.** At 25 tools, cache-aware TokenOS matches the baseline's
  cost; it does not beat it.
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
- **The conversation runtime is demonstrated, not benchmarked.** The Playground's RAG,
  memory and compaction are measured for tokens and cost. Answer quality has no
  ground-truth test set yet; you judge it by comparing the two answers side by side.
- **Synthetic tasks.** The tasks are templated and the sandbox is synthetic. They are
  realistic in structure but not drawn from real user traffic.
- **No production hardening.** There is no authentication on the API, no confirmation
  gate for destructive tools and no prompt-injection tests.

## Future work

- **Close the gap between simulated and real cache share:** measure cache misses per
  layout from `calls.csv`, price them into the planner, and keep the shared core warm.
- **Learn more from logged usage:** history growth per call, reasoning reserves and
  expected calls per intent, instead of fixed defaults.
- **Re-budget during the run** and set effort per step. Output is now the largest cost
  component.
- **A question-answering benchmark for the conversation runtime** (questions with known
  answers over long documents), so its savings come with an accuracy number. Also an
  LLM-written memory summary, compared against the extractive notes.
- **Public benchmarks** (ToolHop, HotpotQA subsets), dev/test splits and a learned
  (bandit) controller.
- **Security:** redaction, injection tests, a confirmation gate, rate limits and auth.

## Repository layout

```
tokenos/            runtime: controller, tools/, cache, calibration, compiler, ledger, agent/runner
tokenos/envs/       sandbox state, MCP servers, distractor catalogue, 67 tasks with checkers
tokenos/llm/        mock (Luna-calibrated) and OpenAI Responses adapters
tokenos/eval/       eval CLI, shared statistics, charts, HTML/Markdown report
tokenos/chat/       conversation runtime: documents, hybrid retrieval, per-turn controller, append-only session
tokenos/demo.py     one-task explanation for live demos
apps/api, apps/dashboard (Results and Playground pages)
tests/              95 tests (2 live tests skipped without an API key)
results/            evaluations: luna-v0.1, luna-check, v1.0-mock-sweep, ...
docs/               EVALUATION.md (method), DEMO.md (presentation script)
```
