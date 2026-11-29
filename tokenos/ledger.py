"""Budget ledger: per-call cap plus per-task cumulative budget.

The ledger never trusts estimates for accounting: it reconciles against the
provider's reported usage after every call (design decision 1).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tokenos.models import BudgetConfig, Usage


@dataclass
class CallRecord:
    step: int
    planned_input_tokens: int
    usage: Usage
    cost_usd: float
    retry: bool = False


@dataclass
class Ledger:
    budget: BudgetConfig
    calls: list[CallRecord] = field(default_factory=list)

    @property
    def spent_tokens(self) -> int:
        return sum(c.usage.total_tokens for c in self.calls)

    @property
    def spent_cost(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def remaining(self) -> int:
        return self.budget.per_task_budget - self.spent_tokens

    def total_usage(self) -> Usage:
        total = Usage()
        for c in self.calls:
            total.input_tokens += c.usage.input_tokens
            total.cached_input_tokens += c.usage.cached_input_tokens
            total.output_tokens += c.usage.output_tokens
            total.reasoning_tokens += c.usage.reasoning_tokens
        return total

    def can_afford(self, planned_input: int, max_output: int) -> bool:
        """Would a call of this size fit in what is left of the task budget?"""
        return planned_input + max_output <= self.remaining

    def record(self, step: int, planned_input: int, usage: Usage, cost: float, retry: bool = False) -> CallRecord:
        rec = CallRecord(step, planned_input, usage, cost, retry)
        self.calls.append(rec)
        return rec

    def estimate_error(self) -> float:
        """Mean relative error of planned vs. actual input tokens (planner health check)."""
        pairs = [(c.planned_input_tokens, c.usage.input_tokens) for c in self.calls if c.usage.input_tokens]
        if not pairs:
            return 0.0
        return sum(abs(p - a) / a for p, a in pairs) / len(pairs)
