"""Evaluation CLI: run N tasks under each configuration and write CSVs.

    python -m tokenos.eval.cli --n 20 --modes baseline,tokenos --model mock --repeats 1

Writes <out>/runs.csv (one row per run) and <out>/summary.csv (one row per mode).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

from tokenos.agent.runner import execute_run
from tokenos.envs.commerce.tasks import TASKS
from tokenos.models import BudgetConfig, RunRequest, RunResult
from tokenos.storage.db import Store

RUN_FIELDS = [
    "label",
    "repeat",
    "task_id",
    "mode",
    "model",
    "policy",
    "status",
    "success",
    "steps",
    "llm_calls",
    "tools_exposed",
    "tool_recall",
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "billed_cost_usd",
    "latency_ms",
    "eval_reason",
    "run_id",
]


def summarize(rows: list[RunResult]) -> dict:
    succ = sum(r.success for r in rows)
    tokens = sum(r.usage.total_tokens for r in rows)
    cost = sum(r.billed_cost_usd for r in rows)
    inp = sum(r.usage.input_tokens for r in rows)
    lat = sorted(r.latency_ms for r in rows)
    recalls = [r.tool_recall for r in rows if r.tool_recall is not None]
    return {
        "runs": len(rows),
        "successes": succ,
        "success_rate": round(succ / len(rows), 4) if rows else 0.0,
        "total_tokens": tokens,
        "tokens_per_success": round(tokens / succ, 1) if succ else None,
        "cost_usd": round(cost, 6),
        "cost_per_success_usd": round(cost / succ, 8) if succ else None,
        "cache_hit_ratio": round(sum(r.usage.cached_input_tokens for r in rows) / inp, 4) if inp else 0.0,
        "latency_p50_ms": round(statistics.median(lat), 1) if lat else None,
        "latency_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        "mean_tool_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
    }


async def run_eval(
    n: int, modes: list[str], model: str, repeats: int, budget: BudgetConfig, store: Store | None, label: str
) -> dict[str, list[tuple[int, RunResult]]]:
    task_ids = list(TASKS)[:n]
    results: dict[str, list[tuple[int, RunResult]]] = {m: [] for m in modes}
    for rep in range(repeats):
        for tid in task_ids:
            for mode in modes:
                r = await execute_run(
                    RunRequest(task_id=tid, mode=mode, model=model, budget=budget), store=store, eval_label=label
                )
                results[mode].append((rep, r))
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=len(TASKS), help="number of tasks (benchmark order)")
    p.add_argument("--modes", default="baseline,tokenos")
    p.add_argument("--model", default="mock")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--per-call-cap", type=int, default=BudgetConfig().per_call_cap)
    p.add_argument("--per-task-budget", type=int, default=BudgetConfig().per_task_budget)
    p.add_argument("--out", default="results")
    p.add_argument("--label", default=None)
    p.add_argument("--no-store", action="store_true", help="do not persist runs to the database")
    p.add_argument(
        "--assert-smoke",
        action="store_true",
        help="exit non-zero unless TokenOS matches baseline success and uses fewer tokens per success",
    )
    a = p.parse_args(argv)

    label = a.label or datetime.now(UTC).strftime("eval-%Y%m%dT%H%M%S")
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    budget = BudgetConfig(per_call_cap=a.per_call_cap, per_task_budget=a.per_task_budget)
    store = None if a.no_store else Store()
    results = asyncio.run(run_eval(a.n, modes, a.model, a.repeats, budget, store, label))

    out = Path(a.out) / label
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        for rows in results.values():
            for rep, r in rows:
                w.writerow(
                    {
                        "label": label,
                        "repeat": rep,
                        "task_id": r.task_id,
                        "mode": r.mode,
                        "model": r.model,
                        "policy": r.policy,
                        "status": r.status,
                        "success": int(r.success),
                        "steps": r.steps,
                        "llm_calls": r.llm_calls,
                        "tools_exposed": r.tools_exposed,
                        "tool_recall": r.tool_recall,
                        "input_tokens": r.usage.input_tokens,
                        "cached_input_tokens": r.usage.cached_input_tokens,
                        "uncached_input_tokens": r.usage.uncached_input_tokens,
                        "output_tokens": r.usage.output_tokens,
                        "reasoning_tokens": r.usage.reasoning_tokens,
                        "total_tokens": r.usage.total_tokens,
                        "billed_cost_usd": round(r.billed_cost_usd, 8),
                        "latency_ms": round(r.latency_ms, 1),
                        "eval_reason": r.eval_reason,
                        "run_id": r.run_id,
                    }
                )
    summaries = {m: summarize([r for _, r in rows]) for m, rows in results.items()}
    with open(out / "summary.csv", "w", newline="") as f:
        fields = ["mode", *next(iter(summaries.values())).keys()]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for m, s in summaries.items():
            w.writerow({"mode": m, **s})

    print(f"\nTokenOS eval {label}  model={a.model}  tasks={a.n}  repeats={a.repeats}")
    for m, s in summaries.items():
        print(
            f"  {m:9s} success {s['successes']}/{s['runs']}  tokens/success {s['tokens_per_success']}  "
            f"cost/success ${s['cost_per_success_usd']}  cache {s['cache_hit_ratio']:.0%}  "
            f"tool recall {s['mean_tool_recall']}"
        )
    print(f"  wrote {out / 'runs.csv'} and {out / 'summary.csv'}")

    if a.assert_smoke and {"baseline", "tokenos"} <= set(summaries):
        b, t = summaries["baseline"], summaries["tokenos"]
        ok = t["successes"] >= b["successes"] and (t["tokens_per_success"] or 1e18) < (b["tokens_per_success"] or 0)
        print("  smoke assertion:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
