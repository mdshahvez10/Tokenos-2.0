"""Token Controller V0: deterministic heuristics over fixed policy templates.

V0 decides once per task. Re-budgeting during the run is future work (see README).
Reasoning is an effort setting, never a token share (design decision 2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

from tokenos.models import Allocation, BudgetConfig, Effort

# Fractions of the per-call *input* cap. Output is reserved separately.
POLICY_TEMPLATES: dict[str, dict] = {
    "DIRECT": {
        "budgets": {"system": 0.10, "tool_schema": 0.00, "task": 0.10, "trajectory": 0.80},
        "max_tools": 0,
        "effort": "low",
    },
    "TOOL_LIGHT": {
        "budgets": {"system": 0.08, "tool_schema": 0.40, "task": 0.07, "trajectory": 0.45},
        "max_tools": 8,
        "effort": "low",
    },
    "MULTI_STEP": {
        "budgets": {"system": 0.06, "tool_schema": 0.34, "task": 0.05, "trajectory": 0.55},
        "max_tools": 10,
        "effort": "medium",
    },
}

# Placeholder p90 reasoning-token reserves per effort level.
# TODO(future work): replace with p90 values learned from logged usage per (effort, step type).
REASONING_RESERVE: dict[str, int] = {"low": 512, "medium": 2048, "high": 8192}
ANSWER_RESERVE = 512

_ACTION_VERBS = re.compile(
    r"\b(refund|cancel|update|change|reserve|release|order|place|apply|add|create|ship|check|find|schedule|book|"
    r"open|log|assign|close|resolve|move|reschedule)\b",
    re.I,
)
_TOOLISH = re.compile(
    r"\b(customer|order|product|inventory|stock|coupon|shipment|address|ticket|callback|call|meeting|event|"
    r"calendar|appointment|account)\b",
    re.I,
)
_PERSON = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+\b")


@dataclass(frozen=True)
class TaskFeatures:
    action_verbs: int
    needs_tools: bool
    entities: int


def extract_features(task: str) -> TaskFeatures:
    verbs = len(_ACTION_VERBS.findall(task))
    entities = (
        len(re.findall(r"\b[A-Z]{1,3}-?\d{2,}\b", task))
        + len(re.findall(r"\S+@\S+", task))
        + len(_PERSON.findall(task))
    )
    needs_tools = bool(_TOOLISH.search(task)) or verbs > 0 or entities > 0
    return TaskFeatures(action_verbs=verbs, needs_tools=needs_tools, entities=entities)


class TokenController(Protocol):
    def allocate(self, task: str, budget: BudgetConfig) -> Allocation: ...


class HeuristicController:
    """Pick a policy template from transparent task features."""

    def choose_policy(self, f: TaskFeatures) -> str:
        if not f.needs_tools:
            return "DIRECT"
        if f.action_verbs >= 3 or f.entities >= 2:
            return "MULTI_STEP"
        return "TOOL_LIGHT"

    def allocate(self, task: str, budget: BudgetConfig) -> Allocation:
        policy = self.choose_policy(extract_features(task))
        tpl = POLICY_TEMPLATES[policy]
        effort: Effort = tpl["effort"]
        return Allocation(
            policy=policy,
            per_call_cap=budget.per_call_cap,
            component_budgets={k: int(v * budget.per_call_cap) for k, v in tpl["budgets"].items()},
            tool_top_k=tpl["max_tools"],
            effort=effort,
            reasoning_reserve=REASONING_RESERVE[effort],
            answer_reserve=ANSWER_RESERVE,
        )


class BaselineController:
    """Full-context baseline: every tool, full history, fixed medium effort, no cap."""

    def allocate(self, task: str, budget: BudgetConfig) -> Allocation:
        big = 10**9
        return Allocation(
            policy="BASELINE_FULL",
            per_call_cap=big,
            component_budgets={"system": big, "tool_schema": big, "task": big, "trajectory": big},
            tool_top_k=10**6,
            effort="medium",
            reasoning_reserve=REASONING_RESERVE["medium"],
            answer_reserve=ANSWER_RESERVE,
        )
