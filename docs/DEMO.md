# Presenting TokenOS

A 12-minute demo for a viva or project review. Commands are for Windows `cmd`, run from the
project folder.

## Before you start (the evening before)

- [ ] Docker Desktop is running, then `docker compose up -d --build` (v1.1 adds a PDF library,
      so rebuild once).
- [ ] `curl localhost:8000/healthz` reports `"version":"1.1.0"`.
- [ ] `.env` has a working `TOKENOS_OPENAI_API_KEY`. Without one, the Playground falls back to
      the offline mock model: same token accounting, stand-in answers.
- [ ] **Pick a long PDF**, ideally 50+ pages. Your own project report or a long research paper
      works well. The longer it is, the clearer the effect. Write 12–15 questions about it in
      a text file, one per line. Include a few follow-ups ("what about its limitations?") and
      one "summarise everything we discussed".
- [ ] Rehearse once: Playground → upload → paste the questions → **Run all**. It takes a few
      minutes on Luna and costs a few US cents.
- [ ] Open <http://localhost:8501>: *Results* with `luna-v1.0` selected, and *Playground* in a
      second tab.
- [ ] Have a backup report that opens without internet:
      `docker compose exec worker python -m tokenos.eval.report results/luna-v1.0 --offline`.
- [ ] Optional: compare the luna-v1.0 day's cost in your OpenAI usage dashboard with the
      report's total. TokenOS bills from its own price table, so an examiner may ask.

## The flow

### 1. The problem (1 minute)

> Every LLM call resends context: tool definitions, documents, the whole conversation. It
> grows with every turn and every tool. Each part has known optimisations, used on their own.
> TokenOS binds them under one runtime that manages the token budget live. My first version
> showed why the binding matters: cutting tokens alone cut them by 42% but *raised* cost by
> 19%, because it broke the provider's prompt caching.

### 2. Live: a long conversation with a document (4 minutes)

Playground → *Chat with a document*. Upload the PDF and note the caption: *N pages · ~X tokens.
The baseline sends all of it on every turn.* Open *Play a long conversation*, paste your
questions, and click **Run all**.

While it runs, explain what happens on every turn:
1. The **controller** classifies the question and sets this turn's effort and how many
   passages to fetch.
2. **RAG** adds only the relevant passages that aren't in context yet.
3. **Memory** keeps the newest turns word for word and older turns as short notes.
4. Everything is **append-only**, so the provider caches the whole previous prompt.
5. When a budget fills up, TokenOS **compacts** once and carries on.

Then point at:
- **The context chart:** the baseline line climbs with every turn; TokenOS stays below
  its cap and saw-tooths at each compaction.
- **The tiles:** tokens and cost compared with the baseline for the whole conversation.
- **This turn's budget:** each component, used against its budget.
- **The answers side by side:** let the examiners compare them; TokenOS answered from a fraction of the context.
- **"What TokenOS decided on the last turn":** the policy, passages, memory notes and
  compactions.

> In long conversations, more context isn't just more expensive. Model accuracy drops as input
> grows ("Lost in the Middle", "Context Rot"). TokenOS keeps every turn bounded, however long
> the conversation runs.

### 3. Live: an agent task (1 minute)

Playground → *Agent task*. Type any instruction, for example *"Check Aarav Shah's orders,
cancel the one that is still pending and book a 15-minute follow-up call on 2026-11-06 at
11:00"*, with the catalogue at 250 tools. Click **Run**, then show the tools TokenOS chose
out of 250, and the tokens and cost against the baseline.

### 4. The measured results (3 minutes)

The Results page with `luna-v1.0` (603 real runs, 100% success):

| Tools | Tokens vs baseline | Cost vs baseline | Lean (no cache planner) |
|---|---|---|---|
| 25 | −30% | −1% (parity) | +67% |
| 100 | −72% | −24% | 0% |
| 250 | −88% | −55% | −44% |

Show the **tokens chart** (the baseline climbs, TokenOS is flat), the **cost breakdown**, and
the **Token estimates** tab (planned against provider tokens, on the diagonal).

### 5. What went wrong, and how it was fixed (2 minutes)

Use the README table. Every real-model check found something the simulator couldn't:
- **the cache minimum** led to the cache planner;
- **token estimates off by 20%** led to separate factors per prompt part;
- **an ambiguous task** was reworded;
- **stale calibration** now learns only from the current version.

In the Playground, the conversation runtime first cost 13% *more* than the baseline. The
memory changed the prompt every turn and broke caching, which is the same lesson again, and
it was fixed by making the context append-only.

### 6. Limitations and future work (1 minute)

- **Single provider.**
- **A heuristic controller.**
- **Synthetic agent tasks.**
- **The conversation runtime has no accuracy benchmark yet.**
- **The real cache share is below the simulated one.**

Next: a QA benchmark over long documents, learning budgets from logged usage, and
re-budgeting during a task.

## Likely questions

**What is new, if every technique already exists?**
Binding them under one runtime budget, and finding out what goes wrong when they interact.
Optimising one component on its own (fewer tools) raised cost by 19–67% on a real model,
because it broke caching. The orchestrator prices the whole prompt, so the savings add up
instead of cancelling.

**Why is TokenOS still cheaper at large scale if the baseline is cached?**
Cached tokens still cost 10%, and caches expire after minutes of inactivity. At 250 tools the
baseline sends about 13k input tokens per call; TokenOS sends about 1.5k. In a long chat over a long document
the gap grows every turn.

**Why not just send fewer tools?**
That was v0.1: 42% fewer tokens, 19% higher cost. In the final run, the lean ablation costs 67%
more than the baseline at 25 tools.

**Isn't padding the prompt, or keeping old passages, wasteful?**
Only if it isn't priced. A cached token costs a tenth of a new one, so keeping a stable prefix
is often cheaper than rewriting a shorter one. The planner and the append-only design both
come from that.

**How do you know quality isn't hurt?**
For agent tasks, every run is checked by state diff (603/603 succeeded), and success is
compared with McNemar's test. For conversations, the two answers are shown side by side; an
accuracy benchmark is future work.

**Why does the per-turn controller keep input shares fixed?**
If the layout changed with every question, the context would have to be rebuilt and the
cache lost. The controller varies what doesn't break the cache: retrieval depth, reasoning
effort and output length.

**What is compaction?**
When a budget fills, TokenOS rebuilds the context once. Old turns become notes, the passages
the current question needs stay, and the newest turns are kept verbatim. Then it is
append-only again for several turns.

**Is TokenOS cheaper at 25 tools?**
No: it costs the same (−1%, CI −7% to +6%) with 30% fewer tokens. The claim is that the cache
planner removes the 67% penalty of a lean prompt, and that the saving grows with scale.

**Why use a mock model at all?**
It makes the harness reproducible and free: CI runs the benchmark on every commit. Research
claims come from the Luna runs.

## If something goes wrong

| Symptom | Fix |
|---|---|
| Playground says the API key is not set | Add it to `.env`, run `docker compose up -d`, and reload; or pick the `mock` model |
| `ABORTED: 5 runs in a row ended with an error … 401` | The key expired: replace it in `.env` and run `docker compose up -d` |
| "no text could be extracted" for a PDF | It is a scanned PDF (images). Use a text PDF, or a `.txt` copy |
| `Cannot connect to the Docker daemon` | Start Docker Desktop and wait for *running* |
| No internet | Use the mock model in the Playground, and the `--offline` report |

## References

- N. F. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", *TACL* 12,
  2024. <https://aclanthology.org/2024.tacl-1.9/>
- K. Hong, A. Troynikov, J. Huber, "Context Rot: How Increasing Input Tokens Impacts LLM
  Performance", Chroma technical report, 2025. <https://research.trychroma.com/context-rot>
- OpenAI, "Prompt Caching in the API" (1,024-token minimum; caches typically cleared after
  5–10 minutes of inactivity). <https://openai.com/index/api-prompt-caching>
