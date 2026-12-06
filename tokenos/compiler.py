"""Prompt compiler: builds each LLM request under the controller's allocation.

Sections are ordered from most stable to most volatile so provider prefix
caches stay warm (design decision 4):

    system  ->  tool schemas (append-only within a run)  ->  task  ->  trajectory (append-only)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from tokenos.models import Allocation, LLMRequest, Message, ToolSpec
from tokenos.tokens import count_json, count_text
from tokenos.tools.registry import tool_wire_format

SYSTEM_PROMPT = (
    "You are an operations agent for an online store. Use the provided tools to complete the "
    "user's task exactly as stated. Look records up instead of guessing identifiers. Do not make "
    "changes the task did not ask for. When the task is complete, or cannot be completed, reply "
    "with a short final answer that states the outcome and the identifiers involved."
)


def message_tokens(m: Message, model: str | None = None) -> int:
    if m.kind == "tool_call" and m.tool_call:
        return count_json({"name": m.tool_call.name, "arguments": m.tool_call.arguments}, model, "trajectory") + 4
    return count_text(m.content, model, "trajectory") + 4


def stable_prefix_hash(tools: list[ToolSpec]) -> str:
    """Identifies the cacheable prefix (system prompt + exact tool block) across runs."""
    blob = SYSTEM_PROMPT + json.dumps([tool_wire_format(t) for t in tools], separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def first_prompt_parts(task: str, tools: list[ToolSpec], model: str | None) -> tuple[int, int]:
    """(text tokens, tool-schema tokens) of the first request, before any history."""
    return count_text(SYSTEM_PROMPT, model) + count_text(task, model) + 4, sum(t.schema_tokens for t in tools)


def first_prompt_tokens(task: str, tools: list[ToolSpec], model: str | None) -> int:
    return sum(first_prompt_parts(task, tools, model))


@dataclass
class CompiledPrompt:
    request: LLMRequest
    breakdown: dict[str, int]
    planned_input_tokens: int
    prefix_hash: str
    externalized: list[str] = field(default_factory=list)


class PromptCompiler:
    def compile(
        self,
        *,
        model: str,
        task: str,
        tools: list[ToolSpec],
        trajectory: list[Message],
        allocation: Allocation,
        cache_key: str | None,
    ) -> CompiledPrompt:
        budgets = allocation.component_budgets
        externalized: list[str] = []

        # Fit the trajectory: externalize the oldest tool results first. Raw content
        # stays in the artifact store; only the in-context copy becomes a stub.
        traj = [m.model_copy() for m in trajectory]
        traj_tokens = sum(message_tokens(m, model) for m in traj)
        for m in traj:
            if traj_tokens <= budgets["trajectory"]:
                break
            if m.kind == "tool_result" and m.evidence_ref and not m.content.startswith('{"_externalized"'):
                before = message_tokens(m, model)
                m.content = json.dumps({"_externalized": m.evidence_ref})
                traj_tokens -= before - message_tokens(m, model)
                externalized.append(m.evidence_ref)

        breakdown = {
            "system": count_text(SYSTEM_PROMPT, model),
            "tool_schema": sum(t.schema_tokens for t in tools),
            "task": count_text(task, model) + 4,
            "trajectory": traj_tokens,
        }
        messages = [Message(kind="user", content=task), *traj]
        return CompiledPrompt(
            request=LLMRequest(
                model=model,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=messages,
                effort=allocation.effort,
                max_output_tokens=allocation.max_output_tokens,
                cache_key=cache_key,
            ),
            breakdown=breakdown,
            planned_input_tokens=sum(breakdown.values()),
            prefix_hash=stable_prefix_hash(tools),
            externalized=externalized,
        )
