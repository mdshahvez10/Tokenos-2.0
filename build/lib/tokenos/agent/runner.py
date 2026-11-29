"""Agent run loop. Orchestrator-free: plain asyncio over the manager interfaces.

baseline : every tool, raw tool results, fixed medium effort, no per-call cap.
tokenos  : V0 controller -> policy template -> top-k tools under a schema budget,
           compacted tool results with evidence refs, per-call cap and per-task budget.
"""

from __future__ import annotations

import json
import time
import uuid

from tokenos import BENCHMARK_VERSION, CONTROLLER_VERSION
from tokenos.compaction import compact_result
from tokenos.compiler import PromptCompiler
from tokenos.config import get_settings, git_commit
from tokenos.controller import REASONING_RESERVE, BaselineController, HeuristicController
from tokenos.envs.commerce.server import build_server
from tokenos.envs.commerce.state import CommerceState
from tokenos.envs.commerce.tasks import TASKS
from tokenos.ledger import Ledger
from tokenos.llm.base import LLMAdapter, get_llm
from tokenos.mcp_adapter import SDKv2Adapter
from tokenos.models import Allocation, LLMResponse, Message, RunRequest, RunResult
from tokenos.pricing import billed_cost
from tokenos.storage.db import Store
from tokenos.telemetry import get_tracer

_LOWER = {"high": "medium", "medium": "low", "low": "low"}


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


async def _call_with_guard(
    llm: LLMAdapter, compiled, alloc: Allocation, rec: _Recorder, ledger: Ledger, model: str, step: int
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
) -> RunResult:
    settings = get_settings()
    model = req.model or settings.default_model
    task = TASKS[req.task_id]
    if store and run_id is None:
        run_id = store.create_run(
            task_id=task.task_id, mode=req.mode, model=model, budget=req.budget.model_dump(), eval_label=eval_label
        )
    run_id = run_id or str(uuid.uuid4())
    rec = _Recorder(store, run_id)
    llm = llm or get_llm(model)
    tracer = get_tracer()
    t_start = time.perf_counter()
    rec.update(
        status="running",
        controller_version=CONTROLLER_VERSION,
        benchmark_version=BENCHMARK_VERSION,
        git_commit=git_commit(),
    )

    result = RunResult(run_id=run_id, task_id=task.task_id, mode=req.mode, model=model, status="failed", success=False)
    state = CommerceState()
    initial = state.snapshot()
    ledger = Ledger(req.budget)
    compiler = PromptCompiler()

    with tracer.start_as_current_span("tokenos.run") as run_span:
        run_span.set_attribute("tokenos.run_id", run_id)
        run_span.set_attribute("tokenos.mode", req.mode)
        try:
            async with SDKv2Adapter(build_server(state)) as mcp:
                from tokenos.tools.registry import ToolRegistry

                registry = ToolRegistry(await mcp.list_tools())
                controller = BaselineController() if req.mode == "baseline" else HeuristicController()
                with tracer.start_as_current_span("controller.allocate"):
                    alloc = controller.allocate(task.prompt, req.budget)
                if req.mode == "baseline":
                    tools = list(registry.tools)
                else:
                    tools = registry.select(task.prompt, alloc.component_budgets["tool_schema"], alloc.tool_top_k)
                exposed = {t.name for t in tools}
                result.policy, result.tools_exposed = alloc.policy, len(tools)
                result.tool_recall = len(exposed & set(task.gold_tools)) / len(task.gold_tools)
                side_effects = {t.name: t.side_effect for t in registry.tools}
                rec.event(0, "allocation", alloc.model_dump())
                rec.event(
                    0,
                    "tool_selection",
                    {
                        "catalogue": len(registry.tools),
                        "exposed": sorted(exposed),
                        "schema_tokens": sum(t.schema_tokens for t in tools),
                        "recall": result.tool_recall,
                    },
                )
                rec.update(policy=alloc.policy)

                trajectory: list[Message] = []
                final_text, status = "", "failed"
                for step in range(1, settings.max_steps + 1):
                    compiled = compiler.compile(
                        model=model,
                        task=task.prompt,
                        tools=tools,
                        trajectory=trajectory,
                        allocation=alloc,
                        cache_key=run_id,
                    )
                    if compiled.externalized:
                        rec.event(step, "externalized", {"evidence_refs": compiled.externalized})
                    if req.mode == "tokenos" and compiled.planned_input_tokens > alloc.per_call_cap:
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
                        ref = f"{run_id[:8]}-s{step}-{i}"
                        rec.artifact(ref, step, call.name, call.arguments, payload)
                        rec.event(
                            step,
                            "tool_call",
                            {
                                "tool": call.name,
                                "side_effect": side_effects.get(call.name),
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
    )
    return result
