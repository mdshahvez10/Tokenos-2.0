# Presenting TokenOS

A 10-minute demo for a viva or project review. Commands are for Windows `cmd`, run from the
project folder; on macOS or Linux they are the same.

## Before you start

- [ ] Docker Desktop is running, then `docker compose up -d --build`.
- [ ] `curl localhost:8000/healthz` reports `"version":"1.0.0"`.
- [ ] For a real-model demo, `.env` has a working `TOKENOS_OPENAI_API_KEY`. Without one,
      everything below works with the mock model.
- [ ] The dashboard is open at <http://localhost:8501> with the evaluation `luna-v1.0`
      selected (or `v1.0-mock-sweep` until the real run exists).
- [ ] A backup copy of the report that opens without internet:
      `docker compose exec worker python -m tokenos.eval.report results/luna-v1.0 --offline`,
      then open `results\luna-v1.0\report.html`.
- [ ] Terminal font enlarged and window wide (the demo prints 100-character lines).

## The flow

### 1. The problem (1 minute)

Show the v0.1 table at the top of the README.

> An agent sends every tool definition on every call. We first cut that down to the tools
> each task needs, and tokens fell 42%, but cost rose 19%. OpenAI caches a prompt prefix only
> once it reaches 1,024 tokens, and cached tokens cost a tenth. Our lean prompts were under
> the line and never got cached; the big baseline prompts did. So TokenOS optimises cost,
> not tokens.

### 2. One task, live (3 minutes)

```bat
docker compose exec worker python -m tokenos.demo --catalog-size 250
```

It runs offline in a few seconds. Point at, in order:

1. **`tools chosen: 13 of 250`.** Retrieval found the tools this task needs among 250.
2. **`bundled with …`.** `create_order` needs a `product_id`, so the tool that finds
   products came with it.
3. **`cache layout: FILL` (or `CORE`) and the prices it compared.** Lean is under 1,024
   tokens, so it is padded past the line because that is cheaper. Or, with history, it
   uses a shared opening that other runs keep warm.
4. **The per-call table.** The baseline sends about 13,000 input tokens per call; TokenOS
   sends about 1,200, and from call 2 most of it is in the *cached* column.
5. **The result line.** Both modes solved the task, and TokenOS cost about 80% less.

To show a real model as well (it costs well under one US cent and takes a minute or two):

```bat
docker compose exec worker python -m tokenos.demo --model gpt-5.6-luna --catalog-size 25 --warm 12
```

`--warm 12` first runs 12 other tasks, so the shared core forms and is warm, as it is in
the middle of a real workload.

### 3. The results (3 minutes)

In the dashboard:

1. **Headline tiles.** Switch *Headline catalogue* between 25 and 250 tools. Cost
   against the baseline, success and cache share for each mode.
2. **Overview → Cost per successful task.** The baseline's cost grows with the
   catalogue; cache-aware TokenOS stays flat. The lean ablation is above the baseline at
   small catalogues: that is the v0.1 problem, reproduced.
3. **Cost breakdown.** Where the money goes: the lean mode's bill is mostly *uncached*
   input.
4. **Token estimates.** Every call's planned tokens against the provider's count, on the
   diagonal. Lean prompts sit under the 1,024 line and cache-aware ones just above it.
5. **Run explorer.** Click a *TokenOS cache-aware* row (with the source set to
   Database). It shows the policy, the tools sent, the cache layout and each call's plan
   against the provider's count.

### 4. What went wrong, and how it was fixed (2 minutes)

Use the "What the real-model checks taught us" table in the README. The message: every
real-model check found something the simulator could not, and each finding became a
measured fix.

- **Prompts below the cache minimum** led to the cache planner.
- **Token estimates 20% off** led to separate factors per prompt part, fitted to within
  11 tokens.
- **An ambiguous task** was reworded.
- **A calibration that mixed old and new data** now learns only from the current version.

### 5. Limitations and future work (1 minute)

From the README: one provider; a heuristic controller that decides once per task;
synthetic tasks; the mock never calls distractors. Next: learning from logged usage,
re-budgeting during the run, RAG, and public benchmarks.

## Likely questions

**Why not just send fewer tools?**
That was v0.1: 42% fewer tokens, 19% higher cost on a real model. The cache minimum
makes the cheapest prompt not always the shortest one.

**Isn't padding the prompt wasteful?**
Only if it is not priced. The planner computes the expected input cost of each layout
with the billing table and picks the cheapest. Padding is chosen only when the cached
discount on later calls outweighs the extra tokens on the first. The padding tools are
the next-best retrieval candidates, so they also raise the chance the model has the tool
it needs.

**What is the shared core?**
The tools retrieval chooses most often, sorted by name, placed first in every prompt. The
opening is byte-identical across runs and its hash is the cache key, so one run's cache
serves the next, and even call 1 is cached.

**How do you know success is not hurt?**
Every task has a state-diff checker. Success means exactly the intended records changed
and nothing else. Success is compared with McNemar's exact test on paired runs.

**Why use a mock model at all?**
It makes the harness reproducible and free, so CI runs the benchmark on every commit. It
is calibrated to Luna's token counts and cache rule. Research claims come from the Luna
runs; the mock numbers are labelled as a harness check.

**How are the confidence intervals computed?**
With a paired bootstrap over tasks, 2,000 resamples, of the ratio of total costs. The task
is the unit because repeats of a task are correlated. The terminal, CSVs, report and
dashboard use one implementation.

**What happens if the provider changes its caching rules?**
The cache minimum, margin and prices are constants in `tokenos/cache.py` and
`tokenos/pricing.py`. Token factors are re-learned from logged usage. The **Token
estimates** tab shows straight away if the estimates drift.

**How does the controller decide?**
With transparent heuristics: action verbs, emails, IDs and people's names select one of
three policy templates. A learned controller is future work. Fixing the policy lets us
measure the effect of retrieval and caching on their own.

## If something goes wrong

| Symptom | Fix |
|---|---|
| `ABORTED: 5 runs in a row ended with an error … 401` | The API key expired. Put a new one in `.env`, run `docker compose up -d` (it recreates the containers), and retry |
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait for it to say *running* |
| Dashboard shows no evaluations | Set the source to *Results folder*, or run the mock sweep (README) |
| No internet | Use the mock demo, and the `--offline` report prepared beforehand |
