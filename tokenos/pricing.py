"""Per-million-token prices used for billed-cost accounting.

GPT-5.6 Luna/Terra prices are OpenAI's published list prices from the
30 July 2026 update (input / cached input / output). Re-check before a paper run.
"mock" is billed as if it were Luna so baseline-vs-TokenOS costs are comparable.
"""

from __future__ import annotations

from tokenos.models import Usage

PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "mock": (0.20, 0.02, 1.20),
}


def billed_cost(model: str, usage: Usage) -> float:
    inp, cached, out = PRICES.get(model, PRICES["gpt-5.6-luna"])
    return (
        usage.uncached_input_tokens * inp + usage.cached_input_tokens * cached + usage.output_tokens * out
    ) / 1_000_000
