"""Token estimation, calibrated per model.

The raw estimate is ~4 characters per token. Measured on the v0.1 Luna run
(results/luna-v0.1, 31 runs whose call count matched the plan), provider-reported
input tokens were 0.765x the raw estimate (sd 0.01): function tools and JSON are
tokenized more compactly than plain characters suggest. Estimates are multiplied
by the model's factor so cache-threshold decisions are made in real tokens.

Accounting never uses estimates: the ledger always records provider usage, and
`Ledger.estimate_error()` reports any drift from these factors.
"""

from __future__ import annotations

import json
import math
from typing import Any

CHARS_PER_TOKEN = 4.0

# Multiplier from the raw estimate to provider tokens.
TOKEN_FACTOR: dict[str, float] = {
    "gpt-5.6-luna": 0.765,  # measured, luna-v0.1
    "gpt-5.6-terra": 0.765,  # UNVERIFIED: assumed to share Luna's tokenizer
    "mock": 0.765,  # the mock mirrors Luna so offline numbers have the same scale
}


def factor(model: str | None) -> float:
    return TOKEN_FACTOR.get(model or "", 1.0)


def count_text(text: str, model: str | None = None) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN * factor(model))


def count_json(obj: Any, model: str | None = None) -> int:
    return count_text(json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str), model)
