# Evaluation method

This is how TokenOS is evaluated: what is measured, how, and why the numbers can be trusted
(or where they cannot). Every table in the README can be reproduced with the commands at the end.

## Research questions

1. **Cost.** Does TokenOS reduce the billed cost per successful task against a full-context
   agent, at every catalogue size from 25 to 250 tools?
2. **Success.** Does it keep the same task success rate?
3. **Why.** Which part of the bill does it change (uncached input, cached input, output), and
   how much of that comes from cache-aware planning rather than from sending fewer tools? The
   `tokenos_lean` ablation answers this.
4. **Robustness.** Does sending fewer tools make the model call the wrong tool? Near-duplicate
   distractors test this.
5. **Planner accuracy.** Are the token estimates the planner decides with close to the
   provider's counts?

## Benchmark

| | |
|---|---|
| Domains | commerce (16 tools), CRM (5), calendar (4), each on its own MCP server |
| Distractors | 13 near-duplicates of real tools that do something else (e.g. `refund_payment` refunds at the gateway without updating the order; `apply_discount_code` affects only future orders), and 240 plausible tools from 12 other business domains |
| Catalogue sizes | 25 (real tools only) to 278; the sweep uses 25, 50, 100, 250 |
| Tasks | 67 across 10 intents (below); templated over customers, products and dates |
| Success | **state diff**: each task's checker compares the sandbox before and after the run. The right records must change in the right way, and nothing else may change. Calling a write distractor therefore fails the task. The final answer is checked only where the task asks for a statement: an ineligible refund must change nothing *and* say it is not eligible |

| Intent | Tasks | Example | Tools a correct run needs |
|---|---|---|---|
| refund_recent | 8 | Refund the most recent delivered order for aarav.shah@example.com… | find_customer, list_orders, check_refund_eligibility, refund_order |
| refund_oldest | 3 | Check whether the oldest delivered order… is still eligible… refund only if eligible | find_customer, list_orders, check_refund_eligibility |
| cancel_pending | 8 | Cancel the latest pending order for Aarav Shah. | find_customer, list_orders, cancel_order |
| update_address | 4 | Change the shipping address on Aarav Shah's processing order to… | find_customer, list_orders, update_shipping_address |
| apply_coupon | 8 | Apply coupon SAVE10 to the pending order of… | find_customer, list_orders, apply_coupon |
| reserve_stock | 8 | Reserve 2 units of the Aurora 14 Laptop for… | find_customer, find_product, reserve_inventory |
| create_order | 8 | Place an order for 1 Lumen Desk Lamp for… | find_customer, find_product, create_order |
| open_ticket | 8 | Open a high-priority support ticket for… | find_customer, create_ticket |
| schedule_callback | 8 | Schedule a 30-minute callback with Aarav Shah on… | find_customer, create_event |
| cancel_and_follow_up | 4 | Cancel the latest pending order… and schedule a 15-minute follow-up call… | find_customer, list_orders, cancel_order, create_event |

## Modes

| Mode | What it sends | Role |
|---|---|---|
| `baseline` | every tool with its raw MCP schema, raw tool results, medium effort, no budgets | the reference: how a straightforward agent is built |
| `tokenos_lean` | retrieved tools + dependency bundles, cleaned schemas, compacted results, budgets | ablation: TokenOS without the cache planner (the v0.1 behaviour) |
| `tokenos` | the same, plus the cache planner (lean / fill / core) | the system |

All modes use the same provider cache key strategy (`prefix`), the same model and the same
tasks, so the only differences are the ones listed.

## Metrics

| Metric | Definition |
|---|---|
| Success rate | runs whose state-diff check passed ÷ runs |
| **Cost per successful task** | total billed cost of all runs (failed ones included) ÷ successful runs. Failures are not free: their cost is counted against the successes |
| Tokens per successful task | (input + output tokens) ÷ successful runs |
| Cost components | uncached input × input price, cached input × cached price, output × output price, from provider usage |
| Cache-hit share | cached input tokens ÷ input tokens |
| Tool recall | share of a task's required tools that were in the prompt |
| Distractor calls | calls to any tool that is not one of the 25 real tools |
| Estimate error | \|planned input tokens − provider input tokens\| per call (first attempts only) |

Prices (`tokenos/pricing.py`, USD per million tokens, input / cached input / output): Luna
0.20 / 0.02 / 1.20, Terra 2.00 / 0.20 / 12.00. The mock is billed as Luna.

## Statistics

- **Pairing.** Every mode runs the same tasks at the same catalogue size, so comparisons are
  paired by (task, repeat).
- **Cost change against the baseline.** The point estimate is Σ cost(mode) ÷ Σ cost(baseline) − 1.
  Its 95% CI comes from a paired bootstrap (2,000 resamples) with the **task** as the unit,
  because repeats of one task are correlated. One implementation (`tokenos/eval/stats.py`)
  serves the terminal, `summary.csv`, the HTML report and the dashboard, so they all show
  the same interval.
- **Success.** McNemar's exact test on the discordant pairs (solved by one mode only).
- **Cost per success CI.** A bootstrap over tasks, shown as error bars.

## Threats to validity

| Threat | How it is handled |
|---|---|
| The mock is not a model | Mock results are labelled as a harness check. The mock reproduces Luna's per-part token counts and cache rule (median estimate error ~25 tokens on ~1,200-token prompts), but it never calls a distractor and always plans correctly. Research claims come from the Luna runs |
| Cache state depends on run order | Modes alternate task by task, so all modes see the same elapsed time and order. The cache key is a hash of the prompt prefix, so modes share cache only when they send an identical prefix. That can happen when `tokenos` picks the lean layout, and then the lean prompt is under 1,024 tokens and not cached anyway |
| The shared core needs a warm cache | Its expected price assumes a steady stream of tasks, which is how an agent service runs. The first run of a stream pays to write the cache, and that cost is included |
| Calibration leaks between versions | Since v1.0 the calibration learns only from calls made by the current controller version, and multipliers outside 0.8–1.25 are ignored (the `luna-check3` lesson) |
| Prices change | Cost is recomputed from token counts with one pricing table. Re-check the table before reporting |
| Synthetic, templated tasks | They are realistic in structure (lookups, ID dependencies, writes, cross-domain work) but not drawn from real traffic. Public benchmarks are future work |
| Single provider | The factors and cache rule are measured on GPT-5.6 Luna only |

## Reproducing the results

```bash
# Harness check on the mock (about 5 minutes, free)
python -m tokenos.eval.cli --catalog-sizes 25,50,100,250 --modes baseline,tokenos_lean,tokenos --label v1.0-mock-sweep

# The final real-model run (about an hour, roughly $1–2 on Luna)
docker compose exec worker python -m tokenos.eval.cli --model gpt-5.6-luna \
  --catalog-sizes 25,100,250 --modes baseline,tokenos_lean,tokenos --label luna-v1.0

# Tables and charts
python -m tokenos.eval.report results/luna-v1.0 --markdown      # Markdown table + report.html
streamlit run apps/dashboard/app.py                              # interactive
```

An evaluation stops by itself if five runs in a row end with an error (for example a
rejected API key), and prints the error.

## What to look for in the real run

1. Does `tokenos` cost less than `baseline` at **25 tools**, where v0.1 cost 19% more?
2. Does `tokenos_lean` reproduce v0.1's extra cost at small catalogues?
3. Does the **Token estimates** tab show Luna's counts on the diagonal, and do the
   cache-aware first prompts sit above the 1,024 line?
4. Does any mode call a distractor (the `distractor_calls` column), and does that cost it
   success?
5. What share of TokenOS runs use the shared core (`core_share` in `summary.csv`)?
