"""Agent run loop. Orchestrator-free: plain asyncio over the manager interfaces.

baseline     : every tool (raw MCP schemas), raw tool results, fixed medium effort, no per-call cap.
tokenos_lean : v0.1 behaviour plus v0.2 retrieval: hybrid ranking, near-duplicate suppression,
               dependency bundling, cleaned schemas, compacted results, per-call cap and task budget.
tokenos      : tokenos_lean plus the cache planner, which may fill the stable prefix past the
               provider's caching threshold when that is cheaper (see tokenos/cache.py).
"""

from __future__ import annotations

import json
import time
import uuid

from tokenos import BENCHMARK_VERSION, CONTROLLER_VERSION
from tokenos.cache import CACHE_TARGET, DEFAULT_CALLS, plan_cache
from tokenos.calibration import Calibration, learn
from tokenos.compaction import compact_result
from tokenos.compiler import SYSTEM_PROMPT, PromptCompiler, first_prompt_parts, stable_prefix_hash
from tokenos.config import get_settings, git_commit
from tokenos.controller import REASONING_RESERVE, BaselineController, HeuristicController
from tokenos.envs.catalog import CORE_SERVERS, build_servers
from tokenos.envs.sandbox import SandboxState
from tokenos.envs.tasks import TASKS, Task
from tokenos.ledger import Ledger
from tokenos.llm.base import LLMAdapter, get_llm
from tokenos.mcp_adapter import MultiServerAdapter
from tokenos.models import Allocation, BudgetConfig, LLMResponse, Message, RunRequest, RunResult
from tokenos.pricing import billed_cost
from tokenos.storage.db import Store
from tokenos.telemetry import get_tracer
from tokenos.tokens import count_text
from tokenos.tools.embeddings import get_embedder
from tokenos.tools.registry import ToolRegistry
from tokenos.tools.render import render

_LOWER = {"high": "medium", "medium": "low", "low": "low"}
_REAL_TOOLS = {name for meta in CORE_SERVERS.values() for name, _, _ in meta}


class _Recorder:
    """Writes to the store when one is configured; otherwise a no-op (unit tests)."""

    def __init__(self, store: Store | None, run_id: str) -> None:
        self.store, self.run_id = store, run_id

    def event(self, step: int, type_: str, payload: dict) -> None:
        if self.store:
            self.store.add_event(self.run_id, step, type_, payload)

    def usage(self, **fields) -> None:  # noqa: ANN003
        if self.store:
            self.store.add_usage(self.run_id, **fields)

    def artifact(self, *args) -> None:  # noqa: ANN002
        if self.store:
            self.store.add_artifact(self.run_id, *args)

    def update(self, **fields) -> None:  # noqa: ANN003
        if self.store:
            self.store.update_run(self.run_id, **fields)


def shared_core(registry: ToolRegistry, popular: dict[str, int], model: str, schema_mult: float) -> list:
    """Most-often-selected tools, enough to put system + core past the cache target, in a fixed order.

    If the popular tools are too few, the core is padded with further tools in catalogue order
    (real tools are listed first), so the shared opening still crosses the threshold.
    """
    if not popular:
        return []
    size = count_text(SYSTEM_PROMPT, model)
    core = []
    ranked = sorted((n for n in popular if n in registry.by_name), key=lambda n: (-popular[n], n))
    padding = [t.name for t in registry.tools if t.name not in popular]
    for name in ranked + padding:
        tool = registry.by_name[name]
        tokens = registry.schema_tokens(tool, "full")
        core.append(render(tool, "full").model_copy(update={"schema_tokens": tokens}))
        size += round(tokens * schema_mult)
        if size >= CACHE_TARGET:
            return sorted(core, key=lambda t: t.name)
    return []


def freeform_task(instruction: str) -> Task:
    """Any instruction for the sandbox tools. There is no checker: success is not judged, only reported."""
    instruction = " ".join(instruction.split())
    digest = uuid.uuid5(uuid.NAMESPACE_URL, instruction).hex[:8]
    return Task(
        task_id=f"custom-{digest}",
        intent="custom",
        prompt=instruction,
        gold_tools=(),
        check=lambda before, after, text: (True, "free-form task: not checked"),
    )


def cache_key_for(strategy: str, run_id: str, prefix_hash: str) -> str | None:
    if strategy == "run":
        return run_id
    if strategy == "prefix":
        return f"tokenos-{prefix_hash}"
    return None


async def _call_with_guard(
    llm: LLMAdapter,
    compiled,
    alloc: Allocation,
    rec: _Recorder,
    ledger: Ledger,  # noqa: ANN001
    model: str,
    step: int,
) -> LLMResponse | None:
    """Call the LLM; on truncation retry once at lower effort with a larger cap (design decision 2)."""
    tracer = get_tracer()
    request = compiled.request
    for attempt in (0, 1):
        with tracer.start_as_current_span("llm.generate") as span:
            span.set_attribute("tokenos.step", step)
            span.set_attribute("tokenos.effort", request.effort)
            t0 = time.perf_counter()
            resp = await llm.generate(request)
            latency = (time.perf_counter() - t0) * 1000
            span.set_attribute("tokenos.input_tokens", resp.usage.input_tokens)
            span.set_attribute("tokenos.cached_input_tokens", resp.usage.cached_input_tokens)
            span.set_attribute("tokenos.output_tokens", resp.usage.output_tokens)
        cost = billed_cost(model, resp.usage)
        ledger.record(step, compiled.planned_input_tokens, resp.usage, cost, retry=attempt == 1)
        rec.usage(
            step=step,
            retry=attempt == 1,
            model=model,
            effort=request.effort,
            planned_input_tokens=compiled.planned_input_tokens,
            input_tokens=resp.usage.input_tokens,
            cached_input_tokens=resp.usage.cached_input_tokens,
            output_tokens=resp.usage.output_tokens,
            reasoning_tokens=resp.usage.reasoning_tokens,
            billed_cost_usd=cost,
            latency_ms=latency,
            breakdown=compiled.breakdown,
            prompt_hash=compiled.prefix_hash,
            raw_usage=resp.usage.model_dump(),
        )
        if not resp.incomplete:
            return resp
        if attempt == 0:
            effort = _LOWER[request.effort]
            new_cap = max(request.max_output_tokens * 2, REASONING_RESERVE[effort] + alloc.answer_reserve)
            rec.event(
                step,
                "truncation_retry",
                {"from_effort": request.effort, "to_effort": effort, "max_output_tokens": new_cap},
            )
            request = request.model_copy(update={"effort": effort, "max_output_tokens": new_cap})
    rec.event(step, "truncated", {"max_output_tokens": request.max_output_tokens})
    return None


async def execute_run(
    req: RunRequest,
    *,
    store: Store | None = None,
    llm: LLMAdapter | None = None,
    run_id: str | None = None,
    eval_label: str | None = None,
    task: Task | None = None,
) -> RunResult:
    """Run one task. `task` overrides the benchmark lookup (free-form instructions from the Playground)."""
    settings = get_settings()
    model = req.model or settings.default_model
    task = task or TASKS[req.task_id]
    config = {
        "catalog_size": req.catalog_size,
        "cache_key_strategy": settings.cache_key_strategy,
        "embedder": settings.embedder,
    }
    if store and run_id is None:
        run_id = store.create_run(
            task_id=task.task_id,
            mode=req.mode,
            model=model,
            budget=req.budget.model_dump(),
            eval_label=eval_label,
            config=config,
        )
    run_id = run_id or str(uuid.uuid4())
    rec = _Recorder(store, run_id)
    tracer = get_tracer()
    t_start = time.perf_counter()
    rec.update(
        status="running",
        controller_version=CONTROLLER_VERSION,
        benchmark_version=BENCHMARK_VERSION,
        git_commit=git_commit(),
        config=config,
        catalog_size=req.catalog_size,
    )

    result = RunResult(
        run_id=run_id,
        task_id=task.task_id,
        mode=req.mode,
        model=model,
        status="failed",
        success=False,
        catalog_size=req.catalog_size,
        cache_key_strategy=settings.cache_key_strategy,
    )
    state = SandboxState()
    initial = state.snapshot()
    # The baseline is the unconstrained reference: TokenOS's budgets do not apply to it.
    ledger = Ledger(BudgetConfig(per_call_cap=10**9, per_task_budget=10**9) if req.mode == "baseline" else req.budget)
    compiler = PromptCompiler()

    with tracer.start_as_current_span("tokenos.run") as run_span:
        run_span.set_attribute("tokenos.run_id", run_id)
        run_span.set_attribute("tokenos.mode", req.mode)
        try:
            llm = llm or get_llm(model)  # inside the try: a missing API key must end as a stored error
            async with MultiServerAdapter(build_servers(state, req.catalog_size)) as mcp:
                registry = ToolRegistry(await mcp.list_tools(), model=model, embedder=get_embedder(), store=store)
                controller = BaselineController() if req.mode == "baseline" else HeuristicController()
                with tracer.start_as_current_span("controller.allocate"):
                    alloc = controller.allocate(task.prompt, req.budget)

                prefix_tools = None
                if req.mode == "baseline":
                    tools = list(registry.tools)  # raw MCP schemas, as a naive agent sends them
                    result.cache_strategy = "full"
                else:
                    sel = registry.select(task.prompt, alloc.component_budgets["tool_schema"], alloc.tool_top_k)
                    tools = list(sel.tools)
                    rec.event(
                        0,
                        "tool_selection",
                        {
                            "catalogue": len(registry.tools),
                            "exposed": [t.name for t in tools],
                            "bundled": sel.bundled,
                            "suppressed": sel.suppressed,
                            "compacted": sel.compacted,
                            "schema_tokens": sum(t.schema_tokens for t in tools),
                        },
                    )
                    result.cache_strategy = "lean"
                    if req.mode == "tokenos":
                        have = sel.names
                        candidates = [
                            render(t, "full").model_copy(update={"schema_tokens": registry.schema_tokens(t, "full")})
                            for t in sel.ranked
                            if t.name not in have
                        ]
                        expected = (store.mean_calls(alloc.policy, model) if store else None) or DEFAULT_CALLS.get(
                            alloc.policy, 4
                        )
                        cal = learn(store, model) if store else Calibration()
                        text_tokens, schema_tokens = first_prompt_parts(task.prompt, tools, model)
                        core_opt = None
                        core = shared_core(registry, store.popular_tools() if store else {}, model, cal.schema)
                        if core:
                            names = {t.name for t in core}
                            combined = core + [t for t in tools if t.name not in names]
                            shared = count_text(SYSTEM_PROMPT, model) + round(
                                cal.schema * sum(t.schema_tokens for t in core)
                            )
                            first_core = text_tokens + round(cal.schema * sum(t.schema_tokens for t in combined))
                            if first_core <= alloc.per_call_cap:
                                core_opt = (core, first_core, shared)
                        cplan = plan_cache(
                            first_prompt=cal.real_first_prompt(text_tokens, schema_tokens),
                            candidates=candidates,
                            expected_calls=round(expected),
                            model=model,
                            per_call_cap=alloc.per_call_cap,
                            schema_mult=cal.schema,
                            core=core_opt,
                        )
                        if cplan.strategy == "core":
                            names = {t.name for t in cplan.core_tools}
                            tools = cplan.core_tools + [t for t in tools if t.name not in names]
                            prefix_tools = cplan.core_tools
                        else:
                            tools += cplan.fill_tools
                        result.cache_strategy = cplan.strategy
                        rec.event(0, "cache_plan", {**cplan.as_event(), "calibration": cal.as_event()})

                exposed = {t.name for t in tools}
                result.policy, result.tools_exposed = alloc.policy, len(tools)
                result.tool_recall = (
                    len(exposed & set(task.gold_tools)) / len(task.gold_tools) if task.gold_tools else None
                )
                side_effects = {t.name: t.side_effect for t in registry.tools}
                # The cache key names the part of the prompt meant to be shared: the core when one is used.
                prefix_hash = stable_prefix_hash(prefix_tools if prefix_tools is not None else tools)
                cache_key = cache_key_for(settings.cache_key_strategy, run_id, prefix_hash)
                rec.event(
                    0,
                    "allocation",
                    {
                        **alloc.model_dump(),
                        "cache_strategy": result.cache_strategy,
                        "cache_key_strategy": settings.cache_key_strategy,
                        "prefix_hash": prefix_hash,
                        "tool_recall": result.tool_recall,
                    },
                )
                rec.update(policy=alloc.policy, prefix_hash=prefix_hash, cache_strategy=result.cache_strategy)

                trajectory: list[Message] = []
                final_text, status = "", "failed"
                for step in range(1, settings.max_steps + 1):
                    compiled = compiler.compile(
                        model=model,
                        task=task.prompt,
                        tools=tools,
                        trajectory=trajectory,
                        allocation=alloc,
                        cache_key=cache_key,
                    )
                    if compiled.externalized:
                        rec.event(step, "externalized", {"evidence_refs": compiled.externalized})
                    if req.mode != "baseline" and compiled.planned_input_tokens > alloc.per_call_cap:
                        rec.event(step, "per_call_cap_exceeded", {"planned": compiled.planned_input_tokens})
                    if not ledger.can_afford(compiled.planned_input_tokens, alloc.max_output_tokens):
                        status = "budget_exhausted"
                        rec.event(step, "budget_exhausted", {"remaining": ledger.remaining})
                        break
                    resp = await _call_with_guard(llm, compiled, alloc, rec, ledger, model, step)
                    result.steps = step
                    if resp is None:
                        status, final_text = "failed", "response truncated twice"
                        break
                    if ledger.spent_cost > settings.max_cost_usd_per_run:
                        status = "failed"
                        rec.event(step, "cost_cap", {"spent_usd": ledger.spent_cost})
                        break
                    if not resp.tool_calls:
                        final_text, status = resp.text, "completed"
                        break
                    for i, call in enumerate(resp.tool_calls):
                        trajectory.append(Message(kind="tool_call", tool_call=call))
                        with tracer.start_as_current_span("tool.call") as span:
                            span.set_attribute("tokenos.tool", call.name)
                            if call.name not in exposed:
                                payload = {"error": f"tool {call.name} is not available"}
                            else:
                                payload = await mcp.call_tool(call.name, call.arguments)
                        if call.name not in _REAL_TOOLS:
                            result.distractor_calls += 1
                        ref = f"{run_id[:8]}-s{step}-{i}"
                        rec.artifact(ref, step, call.name, call.arguments, payload)
                        rec.event(
                            step,
                            "tool_call",
                            {
                                "tool": call.name,
                                "side_effect": side_effects.get(call.name),
                                "distractor": call.name not in _REAL_TOOLS,
                                "error": payload.get("error"),
                            },
                        )
                        content = payload if req.mode == "baseline" else compact_result(payload, ref)
                        trajectory.append(
                            Message(
                                kind="tool_result",
                                call_id=call.call_id,
                                evidence_ref=ref,
                                content=json.dumps(content, separators=(",", ":")),
                            )
                        )

                ok, reason = task.check(initial, state.snapshot(), final_text)
                result.status, result.success, result.final_text, result.eval_reason = status, ok, final_text, reason
        except Exception as exc:  # noqa: BLE001 - a run must always end with a stored status
            result.status, result.error = "error", f"{type(exc).__name__}: {exc}"

        result.llm_calls = len(ledger.calls)
        result.usage = ledger.total_usage()
        result.billed_cost_usd = ledger.spent_cost
        result.latency_ms = (time.perf_counter() - t_start) * 1000
        run_span.set_attribute("tokenos.success", result.success)

    rec.update(
        status=result.status,
        success=result.success,
        final_text=result.final_text,
        steps=result.steps,
        llm_calls=result.llm_calls,
        input_tokens=result.usage.input_tokens,
        cached_input_tokens=result.usage.cached_input_tokens,
        output_tokens=result.usage.output_tokens,
        reasoning_tokens=result.usage.reasoning_tokens,
        billed_cost_usd=result.billed_cost_usd,
        latency_ms=result.latency_ms,
        error=result.error,
        tools_exposed=result.tools_exposed,
        distractor_calls=result.distractor_calls,
        eval_reason=result.eval_reason,
    )
    return result
