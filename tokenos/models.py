"""Core domain models shared by every module."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

Effort = Literal["low", "medium", "high"]
Mode = Literal["baseline", "tokenos", "tokenos_lean"]


class Component(StrEnum):
    SYSTEM = "system"
    TOOL_SCHEMA = "tool_schema"
    TASK = "task"
    TRAJECTORY = "trajectory"
    MEMORY = "memory"  # TODO(future work): structured working memory
    RAG = "rag"  # TODO(future work): retrieval evidence


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]
    side_effect: Literal["none", "read", "write", "destructive"] = "read"
    server: str = "commerce"
    schema_tokens: int = 0  # measured by the registry, never hand-entered
    render: Literal["raw", "full", "compact"] = "raw"


class ToolCall(BaseModel):
    call_id: str
    name: str
    arguments: dict[str, Any]


class Message(BaseModel):
    """Provider-neutral transcript item."""

    kind: Literal["user", "assistant", "tool_call", "tool_result"]
    content: str = ""
    tool_call: ToolCall | None = None
    call_id: str | None = None
    evidence_ref: str | None = None  # artifact id holding the raw tool result


class LLMRequest(BaseModel):
    model: str
    system: str
    tools: list[ToolSpec]
    messages: list[Message]
    effort: Effort
    max_output_tokens: int
    cache_key: str | None = None


class Usage(BaseModel):
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0

    @property
    def uncached_input_tokens(self) -> int:
        return max(0, self.input_tokens - self.cached_input_tokens)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMResponse(BaseModel):
    text: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    incomplete: bool = False  # true when max_output_tokens truncated the response
    raw: dict[str, Any] = Field(default_factory=dict)


class Allocation(BaseModel):
    """What the controller decides for one LLM call."""

    policy: str
    per_call_cap: int
    component_budgets: dict[str, int]
    tool_top_k: int
    effort: Effort
    reasoning_reserve: int
    answer_reserve: int

    @property
    def max_output_tokens(self) -> int:
        return self.reasoning_reserve + self.answer_reserve


class BudgetConfig(BaseModel):
    per_call_cap: int = Field(default=6000, gt=0)
    per_task_budget: int = Field(default=40000, gt=0)


class RunRequest(BaseModel):
    task_id: str
    mode: Mode = "tokenos"
    model: str | None = None
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    catalog_size: int = Field(default=25, ge=25, le=278)  # 25 real tools; more adds distractors


class RunResult(BaseModel):
    run_id: str
    task_id: str
    mode: Mode
    model: str
    status: Literal["completed", "failed", "budget_exhausted", "error"]
    success: bool
    final_text: str = ""
    steps: int = 0
    llm_calls: int = 0
    usage: Usage = Field(default_factory=Usage)
    billed_cost_usd: float = 0.0
    latency_ms: float = 0.0
    error: str | None = None
    policy: str = ""
    catalog_size: int = 25
    cache_strategy: str = ""  # lean | fill | core (TokenOS), full (baseline)
    cache_key_strategy: str = ""
    tools_exposed: int = 0
    distractor_calls: int = 0
    repeat: int = 0  # set by the eval CLI for paired comparisons
    tool_recall: float | None = None
    eval_reason: str = ""
