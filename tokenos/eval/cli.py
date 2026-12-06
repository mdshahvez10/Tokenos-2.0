"""Evaluation CLI: run tasks under each configuration and catalogue size, write CSVs.

    python -m tokenos.eval.cli --n 67 --modes baseline,tokenos --model mock
    python -m tokenos.eval.cli --catalog-sizes 25,50,100,250 --modes baseline,tokenos_lean,tokenos

Writes, under results/<label>/:
  runs.csv     one row per run, with billed cost split into uncached input, cached input and output
  calls.csv    one row per LLM call: planned tokens per prompt part against the provider's counts
               (needs the database; skipped with --no-store)
  summary.csv  one row per (catalog_size, mode): success, tokens/success, cost/success and its parts,
               cache-hit ratio, latency, tool recall, and a paired comparison with the baseline
               (bootstrap 95% CI over tasks for the cost change, and McNemar's exact test for success)
  report.html  the dashboard's charts in one file

The run stops early when MAX_CONSECUTIVE_ERRORS runs in a row end with an error (for example a
rejected API key), and prints the error, instead of spending an hour producing zero results.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import logging
import statistics
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from tokenos.agent.runner import execute_run
from tokenos.envs.tasks import TASKS
from tokenos.eval.stats import mcnemar_exact, paired_cost_change
from tokenos.models import BudgetConfig, RunRequest, RunResult
from tokenos.pricing import PRICES
from tokenos.storage.db import Store

RUN_FIELDS = [
    "label",
    "catalog_size",
    "repeat",
    "task_id",
    "mode",
    "model",
    "policy",
    "cache_strategy",
    "status",
    "success",
    "steps",
    "llm_calls",
    "tools_exposed",
    "tool_recall",
    "distractor_calls",
    "input_tokens",
    "cached_input_tokens",
    "uncached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "cost_uncached_usd",
    "cost_cached_usd",
    "cost_output_usd",
    "billed_cost_usd",
    "latency_ms",
    "eval_reason",
    "error",
    "run_id",
]
CALL_FIELDS = [
    "label",
    "catalog_size",
    "repeat",
    "task_id",
    "mode",
    "run_id",
    "step",
    "retry",
    "effort",
    "planned_system",
    "planned_tool_schema",
    "planned_task",
    "planned_trajectory",
    "planned_input_tokens",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "billed_cost_usd",
    "latency_ms",
]
MAX_CONSECUTIVE_ERRORS = 5


class EvalAborted(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def cost_parts(r: RunResult) -> tuple[float, float, float]:
    inp, cached, out = PRICES.get(r.model, PRICES["gpt-5.6-luna"])
    u = r.usage
    return (u.uncached_input_tokens * inp / 1e6, u.cached_input_tokens * cached / 1e6, u.output_tokens * out / 1e6)


def summarize(rows: list[RunResult]) -> dict:
    succ = sum(r.success for r in rows)
    tokens = sum(r.usage.total_tokens for r in rows)
    cost = sum(r.billed_cost_usd for r in rows)
    parts = [sum(p) for p in zip(*(cost_parts(r) for r in rows), strict=True)] if rows else [0, 0, 0]
    inp = sum(r.usage.input_tokens for r in rows)
    lat = sorted(r.latency_ms for r in rows)
    recalls = [r.tool_recall for r in rows if r.tool_recall is not None]

    def per_success(x: float) -> float | None:
        return round(x / succ, 8) if succ else None

    return {
        "runs": len(rows),
        "successes": succ,
        "success_rate": round(succ / len(rows), 4) if rows else 0.0,
        "total_tokens": tokens,
        "tokens_per_success": round(tokens / succ, 1) if succ else None,
        "cost_usd": round(cost, 6),
        "cost_per_success_usd": per_success(cost),
        "uncached_input_cost_per_success_usd": per_success(parts[0]),
        "cached_input_cost_per_success_usd": per_success(parts[1]),
        "output_cost_per_success_usd": per_success(parts[2]),
        "cache_hit_ratio": round(sum(r.usage.cached_input_tokens for r in rows) / inp, 4) if inp else 0.0,
        "latency_p50_ms": round(statistics.median(lat), 1) if lat else None,
        "latency_p95_ms": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 1) if lat else None,
        "mean_tool_recall": round(sum(recalls) / len(recalls), 4) if recalls else None,
        "mean_tools_exposed": round(sum(r.tools_exposed for r in rows) / len(rows), 1) if rows else None,
        "distractor_calls": sum(r.distractor_calls for r in rows),
        "fill_share": round(sum(r.cache_strategy == "fill" for r in rows) / len(rows), 3) if rows else 0.0,
        "core_share": round(sum(r.cache_strategy == "core" for r in rows) / len(rows), 3) if rows else 0.0,
    }


def paired_vs_baseline(base: list[RunResult], other: list[RunResult]) -> dict:
    """Pair runs by (task, repeat): cost change with a task-level bootstrap CI, McNemar for success."""
    b = {(r.task_id, r.repeat): r for r in base}
    pairs = [(b[k], r) for r in other if (k := (r.task_id, r.repeat)) in b]
    if not pairs:
        return {}
    per_task: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for x, y in pairs:
        per_task[x.task_id][0] += x.billed_cost_usd
        per_task[x.task_id][1] += y.billed_cost_usd
    only_base = sum(1 for x, y in pairs if x.success and not y.success)
    only_other = sum(1 for x, y in pairs if y.success and not x.success)
    out = {
        "paired_runs": len(pairs),
        "success_only_baseline": only_base,
        "success_only_this": only_other,
        "mcnemar_p": round(mcnemar_exact(only_base, only_other), 4),
    }
    tasks = sorted(per_task)  # same order as the dashboard's groupby, so the bootstrap draws the same samples
    change = paired_cost_change([per_task[t][0] for t in tasks], [per_task[t][1] for t in tasks])
    if change is not None:
        out["cost_change_vs_baseline"], out["cost_change_ci95_low"], out["cost_change_ci95_high"] = (
            round(v, 4) for v in change
        )
    return out


async def run_eval(
    task_ids: list[str],
    modes: list[str],
    model: str,
    repeats: int,
    budget: BudgetConfig,
    sizes: list[int],
    store: Store | None,
    label: str,
    progress: bool = True,
    results: dict[tuple[int, str], list[RunResult]] | None = None,
) -> dict[tuple[int, str], list[RunResult]]:
    """Run every combination; results are collected into `results` as they finish (kept if aborted)."""
    results = results if results is not None else defaultdict(list)
    total, done, streak = len(sizes) * repeats * len(task_ids) * len(modes), 0, 0
    for size in sizes:
        for rep in range(repeats):
            for tid in task_ids:
                for mode in modes:
                    r = await execute_run(
                        RunRequest(task_id=tid, mode=mode, model=model, budget=budget, catalog_size=size),
                        store=store,
                        eval_label=label,
                    )
                    r.repeat = rep
                    results[(size, mode)].append(r)
                    done += 1
                    streak = streak + 1 if r.status == "error" else 0
                    if streak >= MAX_CONSECUTIVE_ERRORS:
                        raise EvalAborted(f"{streak} runs in a row ended with an error; the last was: {r.error}")
                    if progress and (done % 25 == 0 or done == total):
                        print(f"  {done}/{total} runs", file=sys.stderr, flush=True)
    return results


def write_calls(path: Path, results: dict[tuple[int, str], list[RunResult]], store: Store, label: str) -> None:
    """Per-call usage of every run (from the database) as a CSV next to runs.csv."""
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CALL_FIELDS)
        w.writeheader()
        for (size, _), rows in results.items():
            for r in rows:
                for u in store.get_usage(r.run_id):
                    b = u.get("breakdown") or {}
                    w.writerow(
                        {
                            "label": label,
                            "catalog_size": size,
                            "repeat": r.repeat,
                            "task_id": r.task_id,
                            "mode": r.mode,
                            "run_id": r.run_id,
                            "step": u["step"],
                            "retry": int(bool(u.get("retry"))),
                            "effort": u.get("effort"),
                            "planned_system": b.get("system", 0),
                            "planned_tool_schema": b.get("tool_schema", 0),
                            "planned_task": b.get("task", 0),
                            "planned_trajectory": b.get("trajectory", 0),
                            "planned_input_tokens": u.get("planned_input_tokens"),
                            "input_tokens": u.get("input_tokens"),
                            "cached_input_tokens": u.get("cached_input_tokens"),
                            "output_tokens": u.get("output_tokens"),
                            "reasoning_tokens": u.get("reasoning_tokens"),
                            "billed_cost_usd": round(u.get("billed_cost_usd") or 0.0, 8),
                            "latency_ms": round(u.get("latency_ms") or 0.0, 1),
                        }
                    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n", type=int, default=len(TASKS), help="number of tasks, in benchmark order")
    p.add_argument("--intents", default="", help="comma-separated intents to keep, e.g. refund_recent,open_ticket")
    p.add_argument("--modes", default="baseline,tokenos", help="baseline, tokenos, tokenos_lean")
    p.add_argument("--model", default="mock")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--catalog-sizes", default="25", help="comma-separated, from 25 (real tools only) to 278")
    p.add_argument("--per-call-cap", type=int, default=BudgetConfig().per_call_cap)
    p.add_argument("--per-task-budget", type=int, default=BudgetConfig().per_task_budget)
    p.add_argument("--out", default="results")
    p.add_argument("--label", default=None)
    p.add_argument("--no-store", action="store_true", help="do not persist runs to the database")
    p.add_argument(
        "--assert-smoke",
        action="store_true",
        help="exit non-zero unless TokenOS matches baseline success and costs less per success",
    )
    a = p.parse_args(argv)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    label = a.label or datetime.now(UTC).strftime("eval-%Y%m%dT%H%M%S")
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    sizes = [int(s) for s in a.catalog_sizes.split(",") if s.strip()]
    intents = {i.strip() for i in a.intents.split(",") if i.strip()}
    task_ids = [t.task_id for t in TASKS.values() if not intents or t.intent in intents][: a.n]
    budget = BudgetConfig(per_call_cap=a.per_call_cap, per_task_budget=a.per_task_budget)
    store = None if a.no_store else Store()
    results: dict[tuple[int, str], list[RunResult]] = defaultdict(list)
    aborted = ""
    try:
        asyncio.run(run_eval(task_ids, modes, a.model, a.repeats, budget, sizes, store, label, results=results))
    except EvalAborted as exc:
        aborted = exc.message
        print(f"\nABORTED: {aborted}", file=sys.stderr)
        print("  Check TOKENOS_OPENAI_API_KEY in .env (then `docker compose up -d`) and try again.", file=sys.stderr)

    out = Path(a.out) / label
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RUN_FIELDS)
        w.writeheader()
        for (size, _), rows in results.items():
            for r in rows:
                cu, cc, co = cost_parts(r)
                w.writerow(
                    {
                        "label": label,
                        "catalog_size": size,
                        "repeat": r.repeat,
                        "task_id": r.task_id,
                        "mode": r.mode,
                        "model": r.model,
                        "policy": r.policy,
                        "cache_strategy": r.cache_strategy,
                        "status": r.status,
                        "success": int(r.success),
                        "steps": r.steps,
                        "llm_calls": r.llm_calls,
                        "tools_exposed": r.tools_exposed,
                        "tool_recall": r.tool_recall,
                        "distractor_calls": r.distractor_calls,
                        "input_tokens": r.usage.input_tokens,
                        "cached_input_tokens": r.usage.cached_input_tokens,
                        "uncached_input_tokens": r.usage.uncached_input_tokens,
                        "output_tokens": r.usage.output_tokens,
                        "reasoning_tokens": r.usage.reasoning_tokens,
                        "total_tokens": r.usage.total_tokens,
                        "cost_uncached_usd": round(cu, 8),
                        "cost_cached_usd": round(cc, 8),
                        "cost_output_usd": round(co, 8),
                        "billed_cost_usd": round(r.billed_cost_usd, 8),
                        "latency_ms": round(r.latency_ms, 1),
                        "eval_reason": r.eval_reason,
                        "error": r.error or "",
                        "run_id": r.run_id,
                    }
                )
    if store is not None:
        write_calls(out / "calls.csv", results, store, label)

    summary_rows = []
    for size in sizes:
        base = results.get((size, "baseline"), [])
        for mode in modes:
            rows = results.get((size, mode), [])
            if not rows:
                continue
            row = {"catalog_size": size, "mode": mode, **summarize(rows)}
            if mode != "baseline" and base:
                row.update(paired_vs_baseline(base, rows))
            summary_rows.append(row)
    fields = list(dict.fromkeys(k for row in summary_rows for k in row))
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nTokenOS eval {label}  model={a.model}  tasks={len(task_ids)}  repeats={a.repeats}  sizes={sizes}")
    errors = [r for rows in results.values() for r in rows if r.status == "error"]
    if errors:
        print(f"  WARNING: {len(errors)} run(s) ended with an error, e.g. {errors[-1].error}")
    for row in summary_rows:
        cps = row["cost_per_success_usd"]
        change = row.get("cost_change_vs_baseline")
        vs = (
            f"  cost vs baseline {change:+.0%} [{row['cost_change_ci95_low']:+.0%}, {row['cost_change_ci95_high']:+.0%}]"
            if change is not None
            else ""
        )
        print(
            f"  tools={row['catalog_size']:<3} {row['mode']:12s} success {row['successes']}/{row['runs']}  "
            f"tokens/success {row['tokens_per_success']}  cost/success ${cps}  cache {row['cache_hit_ratio']:.0%}"
            f"{vs}"
        )
    try:
        from tokenos.eval.report import write_report

        report = write_report(out)
        print(f"  wrote {out / 'runs.csv'}, {out / 'summary.csv'} and {report}")
    except Exception as exc:  # noqa: BLE001 - a report problem must not fail the evaluation
        print(f"  wrote {out / 'runs.csv'} and {out / 'summary.csv'} (report skipped: {exc})")

    if aborted:
        return 2
    if a.assert_smoke and "baseline" in modes and "tokenos" in modes:
        ok = True
        for size in sizes:
            b = next(r for r in summary_rows if r["catalog_size"] == size and r["mode"] == "baseline")
            t = next(r for r in summary_rows if r["catalog_size"] == size and r["mode"] == "tokenos")
            ok &= t["successes"] >= b["successes"] and (t["cost_per_success_usd"] or 1e9) < (
                b["cost_per_success_usd"] or 0
            )
        print("  smoke assertion:", "PASS" if ok else "FAIL")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
