"""One task, baseline against TokenOS, explained call by call: the live demo.

    python -m tokenos.demo                                        # mock model, 250 tools, offline
    python -m tokenos.demo --task refund-C101 --catalog-size 25
    python -m tokenos.demo --model gpt-5.6-luna --warm 12         # real model (costs a fraction of a cent)

It runs the task once in each mode and prints what TokenOS decided (policy, which tools
it sent and why, which cache layout it chose and the prices it compared), then every LLM
call's input, cached and output tokens and cost, then the totals side by side.

`--warm N` first runs N other tasks in TokenOS mode at the same catalogue size, so the
shared cache core has history to form from and is warm in the provider's cache, as it is
in the middle of a real workload. Runs are stored under the labels `demo` and
`demo-warmup`, so the dashboard shows them too.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
import textwrap

from tokenos.agent.runner import execute_run
from tokenos.calibration import MIN_ROWS
from tokenos.envs.tasks import TASKS
from tokenos.models import RunRequest, RunResult
from tokenos.storage.db import Store

MODES = ("baseline", "tokenos")
LABEL = {"baseline": "Baseline", "tokenos": "TokenOS"}


def _events(store: Store, run_id: str) -> dict[str, dict]:
    return {e["type"]: e["payload"] or {} for e in store.get_events(run_id) if e["step"] == 0}


def _wrap(prefix: str, text: str, width: int = 100) -> str:
    return textwrap.fill(text, width=width, initial_indent=prefix, subsequent_indent=" " * len(prefix))


def explain(store: Store, tokenos_run: RunResult) -> list[str]:
    ev = _events(store, tokenos_run.run_id)
    alloc, sel, plan = ev.get("allocation", {}), ev.get("tool_selection", {}), ev.get("cache_plan", {})
    out = ["TokenOS decisions"]
    out.append(
        f"  policy {alloc.get('policy')} · reasoning effort {alloc.get('effort')} · "
        f"per-call cap {alloc.get('per_call_cap'):,} tokens · tool top-k {alloc.get('tool_top_k')}"
    )
    if sel:
        out.append(_wrap(f"  tools chosen: {len(sel['exposed'])} of {sel['catalogue']} → ", ", ".join(sel["exposed"])))
        for primary, deps in (sel.get("bundled") or {}).items():
            out.append(f"  bundled with {primary}: {', '.join(deps)} (produces an ID it needs)")
        if sel.get("suppressed"):
            out.append(_wrap("  near-duplicates left out: ", ", ".join(sel["suppressed"])))
    if plan:
        prices = [
            (name, plan.get(f"expected_input_cost_{name}_usd"), plan.get(f"first_prompt_{name}"))
            for name in ("lean", "fill", "core")
        ]
        compared = " · ".join(
            f"{name} {first:,} tok ${cost * 1e6:,.0f}µ" for name, cost, first in prices if cost is not None and first
        )
        out.append(f"  cache layout: {plan['strategy'].upper()}   (first prompt and expected input cost: {compared})")
        if plan["strategy"] == "core":
            out.append(
                f"  shared opening: system + {len(plan['core_tools'])} most-used tools = "
                f"{plan['shared_prefix']:,} tokens, identical for every run, so call 1 is already cached"
            )
        elif plan["strategy"] == "fill":
            out.append(
                _wrap(
                    f"  +{len(plan['fill_tools'])} next-best tools to pass the 1,024-token cache minimum: ",
                    ", ".join(plan["fill_tools"]),
                )
            )
        cal = plan.get("calibration") or {}
        if cal.get("schema_mult", 1.0) != 1.0 or cal.get("trajectory_mult", 1.0) != 1.0:
            out.append(
                f"  learned calibration: schema ×{cal['schema_mult']} history ×{cal['trajectory_mult']} "
                f"from {cal['rows']} calls of this version"
            )
        else:
            out.append(
                f"  token estimates: static per-part factors (a refit needs {MIN_ROWS} calls of this version, "
                f"has {cal.get('rows', 0)})"
            )
    return out


def call_table(store: Store, runs: dict[str, RunResult]) -> list[str]:
    out = [
        "Per-call usage (provider counts)",
        f"  {'mode':9} {'call':>4} {'input':>8} {'cached':>8} {'output':>7} {'cost':>10}",
    ]
    for mode, r in runs.items():
        for u in store.get_usage(r.run_id):
            retry = " retry" if u.get("retry") else ""
            out.append(
                f"  {LABEL[mode]:9} {u['step']:>4} {u['input_tokens']:>8,} {u['cached_input_tokens']:>8,} "
                f"{u['output_tokens']:>7,} {u['billed_cost_usd'] * 1e6:>9,.0f}µ{retry}"
            )
    return out


def totals(runs: dict[str, RunResult]) -> list[str]:
    base = runs["baseline"].billed_cost_usd
    out = [
        "Result",
        f"  {'mode':9} {'success':>7} {'calls':>5} {'tools':>5} {'input':>8} {'cached':>8} {'output':>7} {'cost':>10}",
    ]
    for mode, r in runs.items():
        change = f"  ({r.billed_cost_usd / base - 1:+.0%})" if mode != "baseline" and base else ""
        out.append(
            f"  {LABEL[mode]:9} {'yes' if r.success else 'NO':>7} {r.llm_calls:>5} {r.tools_exposed:>5} "
            f"{r.usage.input_tokens:>8,} {r.usage.cached_input_tokens:>8,} {r.usage.output_tokens:>7,} "
            f"{r.billed_cost_usd * 1e6:>9,.0f}µ{change}"
        )
        if not r.success:
            out.append(f"            reason: {r.eval_reason or r.error or r.status}")
    return out


async def run_demo(task_id: str, size: int, model: str, warm: int, store: Store) -> dict[str, RunResult]:
    if warm:
        others = [t for t in TASKS if t != task_id][:warm]
        print(f"Warming up: {len(others)} other tasks in TokenOS mode at {size} tools...", file=sys.stderr)
        for t in others:
            await execute_run(
                RunRequest(task_id=t, mode="tokenos", model=model, catalog_size=size),
                store=store,
                eval_label="demo-warmup",
            )
    runs = {}
    for mode in MODES:
        runs[mode] = await execute_run(
            RunRequest(task_id=task_id, mode=mode, model=model, catalog_size=size), store=store, eval_label="demo"
        )
    return runs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="cancel-follow-C101", help="a task id (see GET /v1/tasks)")
    p.add_argument("--catalog-size", type=int, default=250, help="25 (real tools only) to 278")
    p.add_argument("--model", default="mock")
    p.add_argument("--warm", type=int, default=0, help="run N other tasks first so the shared cache core is warm")
    a = p.parse_args(argv)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if a.task not in TASKS:
        print(f"unknown task {a.task!r}; try one of: {', '.join(list(TASKS)[:8])}, ...", file=sys.stderr)
        return 2
    store = Store()
    runs = asyncio.run(run_demo(a.task, a.catalog_size, a.model, a.warm, store))
    for r in runs.values():
        if r.status == "error":
            print(f"{LABEL[r.mode]} run failed with an error: {r.error}", file=sys.stderr)
            return 1
    print(f"\nTokenOS demo · task {a.task} · {a.catalog_size} tools · model {a.model}")
    print(_wrap("Task: ", TASKS[a.task].prompt))
    print()
    print("\n".join(explain(store, runs["tokenos"])))
    print()
    print("\n".join(call_table(store, runs)))
    print()
    print("\n".join(totals(runs)))
    print("\nµ = millionths of a US dollar. The dashboard shows these runs under the evaluation 'demo'.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
