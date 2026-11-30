"""Cache-aware planning: when is it cheaper to send *more* tokens?

Providers cache a prompt prefix only once it reaches a minimum length (1,024 tokens
for OpenAI). After that, a later call that repeats the prefix pays the cached price,
which for GPT-5.6 is 10% of the input price.

The v0.1 Luna run showed what this means for a lean agent: prompts of 735-978 tokens
never reached the threshold, 62% of runs got no caching at all, and TokenOS used 42%
fewer tokens yet cost 19% more than the full-context baseline.

So for each run the planner prices two layouts with the same pricing table the
ledger bills with:

  lean : the tools retrieval chose.
  fill : the same tools, then the next-best-ranked tools appended until the first
         prompt reaches the threshold plus a safety margin. Later calls then reuse
         the whole previous prompt from the cache.

It picks the cheaper one. The extra tools are the next candidates retrieval would
have chosen anyway, so filling also raises the chance the model has the tool it needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tokenos.models import ToolSpec
from tokenos.pricing import PRICES

CACHE_MIN_TOKENS = 1024  # OpenAI prompt caching minimum; the mock simulates the same rule
SAFETY_MARGIN = 64  # covers estimate error (~1% measured) so the prompt really crosses the threshold
DEFAULT_GROWTH = 110  # trajectory tokens added per step with compaction (calibrated units); TODO(v0.4): learn
DEFAULT_CALLS = {"DIRECT": 1, "TOOL_LIGHT": 4, "MULTI_STEP": 5}


def simulate_input_cost(first_prompt: int, calls: int, model: str, growth: int = DEFAULT_GROWTH) -> tuple[float, int]:
    """Expected input cost (USD) and cached tokens for an append-only run of `calls` calls."""
    inp, cached_price, _ = PRICES.get(model, PRICES["gpt-5.6-luna"])
    cost, cached_total, prev = 0.0, 0, 0
    for i in range(calls):
        prompt = first_prompt + growth * i
        cached = prev if i > 0 and prev >= CACHE_MIN_TOKENS else 0
        cost += ((prompt - cached) * inp + cached * cached_price) / 1_000_000
        cached_total += cached
        prev = prompt
    return cost, cached_total


@dataclass
class CachePlan:
    strategy: str  # "lean" or "fill"
    fill_tools: list[ToolSpec] = field(default_factory=list)
    first_prompt_lean: int = 0
    first_prompt_fill: int = 0
    expected_calls: int = 0
    lean_cost: float = 0.0
    fill_cost: float = 0.0

    def as_event(self) -> dict:
        return {
            "strategy": self.strategy,
            "fill_tools": [t.name for t in self.fill_tools],
            "first_prompt_lean": self.first_prompt_lean,
            "first_prompt_fill": self.first_prompt_fill,
            "expected_calls": self.expected_calls,
            "expected_input_cost_lean_usd": round(self.lean_cost, 8),
            "expected_input_cost_fill_usd": round(self.fill_cost, 8),
            "threshold": CACHE_MIN_TOKENS,
        }


def plan_cache(
    *, first_prompt: int, candidates: list[ToolSpec], expected_calls: int, model: str, per_call_cap: int
) -> CachePlan:
    """Decide lean vs fill. `candidates` are already rendered, next-best-first, with schema_tokens set."""
    lean_cost, _ = simulate_input_cost(first_prompt, expected_calls, model)
    plan = CachePlan(
        "lean",
        first_prompt_lean=first_prompt,
        first_prompt_fill=first_prompt,
        expected_calls=expected_calls,
        lean_cost=lean_cost,
        fill_cost=lean_cost,
    )
    target = CACHE_MIN_TOKENS + SAFETY_MARGIN
    if first_prompt >= target or expected_calls < 2:
        return plan  # already caches, or nothing to reuse
    fill, size = [], first_prompt
    for t in candidates:
        if size >= target:
            break
        if size + t.schema_tokens > per_call_cap:
            continue
        fill.append(t)
        size += t.schema_tokens
    if size < target:
        return plan  # not enough useful material to reach the threshold
    fill_cost, _ = simulate_input_cost(size, expected_calls, model)
    plan.first_prompt_fill, plan.fill_cost = size, fill_cost
    if fill_cost < lean_cost:
        plan.strategy, plan.fill_tools = "fill", fill
    return plan
