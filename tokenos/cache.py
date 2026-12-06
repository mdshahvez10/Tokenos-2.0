"""Cache-aware planning: when is it cheaper to send *more* tokens?

Providers cache a prompt prefix only once it reaches a minimum length (1,024 tokens
for OpenAI). After that, a later call that repeats the prefix pays the cached price,
which for GPT-5.6 is 10% of the input price.

The v0.1 Luna run showed what this means for a lean agent: prompts of 735-978 tokens
never reached the threshold, 62% of runs got no caching at all, and TokenOS used 42%
fewer tokens yet cost 19% more than the full-context baseline.

So for each run the planner prices three layouts with the same pricing table the
ledger bills with:

  lean : the tools retrieval chose.
  fill : the same tools, then the next-best-ranked tools appended until the first
         prompt reaches the threshold plus a safety margin. Later calls then reuse
         the whole previous prompt from the cache.
  core : a shared opening (system prompt + the most-often-selected tools, in a fixed
         order) that is identical for every run, followed by this task's tools. Other
         runs keep that opening warm, so even the first call of a run is cached.

It picks the cheapest. Extra tools are candidates retrieval ranks highly anyway, so
padding also raises the chance the model has the tool it needs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from tokenos.models import ToolSpec
from tokenos.pricing import PRICES

CACHE_MIN_TOKENS = 1024  # OpenAI prompt caching minimum; the mock simulates the same rule
SAFETY_MARGIN = 128  # real tokens; luna-check showed a 64-token margin is too thin once estimates drift
DEFAULT_GROWTH = 130  # real tokens of history added per call (luna-check: 105-180); TODO(future work): learn per intent
DEFAULT_CALLS = {"DIRECT": 1, "TOOL_LIGHT": 4, "MULTI_STEP": 5}
CACHE_TARGET = CACHE_MIN_TOKENS + SAFETY_MARGIN


def simulate_input_cost(
    first_prompt: int, calls: int, model: str, growth: int = DEFAULT_GROWTH, first_cached: int = 0
) -> tuple[float, int]:
    """Expected input cost (USD) and cached tokens for an append-only run of `calls` calls.

    `first_cached` is the part of the first prompt another run already put in the cache
    (a shared prefix of at least CACHE_MIN_TOKENS), or 0.
    """
    inp, cached_price, _ = PRICES.get(model, PRICES["gpt-5.6-luna"])
    cost, cached_total, prev = 0.0, 0, 0
    for i in range(calls):
        prompt = first_prompt + growth * i
        if i == 0:
            cached = first_cached if first_cached >= CACHE_MIN_TOKENS else 0
        else:
            cached = prev if prev >= CACHE_MIN_TOKENS else 0
        cost += ((prompt - cached) * inp + cached * cached_price) / 1_000_000
        cached_total += cached
        prev = prompt
    return cost, cached_total


@dataclass
class CachePlan:
    strategy: str  # "lean", "fill" (per-task padding) or "core" (shared cross-run prefix)
    fill_tools: list[ToolSpec] = field(default_factory=list)
    core_tools: list[ToolSpec] = field(default_factory=list)
    first_prompt_core: int = 0
    shared_prefix: int = 0
    core_cost: float | None = None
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
            "core_tools": [t.name for t in self.core_tools],
            "first_prompt_core": self.first_prompt_core,
            "shared_prefix": self.shared_prefix,
            "expected_input_cost_core_usd": None if self.core_cost is None else round(self.core_cost, 8),
            "threshold": CACHE_MIN_TOKENS,
        }


def plan_cache(
    *,
    first_prompt: int,
    candidates: list[ToolSpec],
    expected_calls: int,
    model: str,
    per_call_cap: int,
    schema_mult: float = 1.0,
    core: tuple[list[ToolSpec], int, int] | None = None,
) -> CachePlan:
    """Choose lean, per-task fill or shared core: the cheapest expected input, in the provider's real tokens.

    `first_prompt` is already in real tokens; candidate schema tokens are planned
    units and are scaled by `schema_mult` (from tokenos.calibration).

    `core` = (core tools, real first prompt with core + task tools, real shared prefix):
    a layout whose opening (system + core tools, in a fixed order) is the same for
    every run, so other runs keep it in the provider cache and even call 1 hits.
    Its price assumes that shared prefix is warm, which holds once a stream of tasks
    runs: only the first run of a stream pays to write it.
    """
    plan = _plan_lean_or_fill(first_prompt, candidates, expected_calls, model, per_call_cap, schema_mult)
    if core is not None and expected_calls >= 1:
        core_tools, first_core, shared = core
        if shared >= CACHE_MIN_TOKENS:
            cost, _ = simulate_input_cost(first_core, expected_calls, model, first_cached=shared)
            plan.core_tools, plan.first_prompt_core, plan.shared_prefix, plan.core_cost = (
                core_tools,
                first_core,
                shared,
                cost,
            )
            if cost < min(plan.lean_cost, plan.fill_cost):
                plan.strategy, plan.fill_tools = "core", []
    return plan


def _plan_lean_or_fill(
    first_prompt: int,
    candidates: list[ToolSpec],
    expected_calls: int,
    model: str,
    per_call_cap: int,
    schema_mult: float,
) -> CachePlan:
    lean_cost, _ = simulate_input_cost(first_prompt, expected_calls, model)
    plan = CachePlan(
        "lean",
        first_prompt_lean=first_prompt,
        first_prompt_fill=first_prompt,
        expected_calls=expected_calls,
        lean_cost=lean_cost,
        fill_cost=lean_cost,
    )
    target = CACHE_TARGET
    if first_prompt >= target or expected_calls < 2:
        return plan  # already caches, or nothing to reuse
    fill, size = [], first_prompt
    for t in candidates:
        if size >= target:
            break
        real = round(t.schema_tokens * schema_mult)
        if size + real > per_call_cap:
            continue
        fill.append(t)
        size += real
    if size < target:
        return plan  # not enough useful material to reach the threshold
    fill_cost, _ = simulate_input_cost(size, expected_calls, model)
    plan.first_prompt_fill, plan.fill_cost = size, fill_cost
    if fill_cost < lean_cost:
        plan.strategy, plan.fill_tools = "fill", fill
    return plan
