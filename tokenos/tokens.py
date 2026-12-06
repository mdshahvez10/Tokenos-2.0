"""Token estimation, calibrated per model and per prompt part.

The raw estimate is ~4 characters per token. Providers tokenize the parts of a
request differently, so each part has its own factor:

  text        system prompt and task                    0.765x raw  (luna-v0.1, 31 runs, sd 0.01)
  tool_schema function definitions                     0.604x raw  (luna-check, 12 calls)
  trajectory  tool calls and JSON tool results          1.284x raw  (luna-check, 12 calls)

The luna-check fit predicts all 12 calls to within 11 tokens. Function definitions
are rendered compactly by the provider, while JSON results full of IDs, dates and
punctuation cost more tokens per character than prose.

`tokenos.calibration` refines these factors from logged usage. Accounting never
uses estimates: the ledger always records provider usage.
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

CHARS_PER_TOKEN = 4.0
Kind = Literal["text", "tool_schema", "trajectory"]

_LUNA = {"text": 0.765, "tool_schema": 0.604, "trajectory": 1.284}
TOKEN_FACTOR: dict[str, dict[str, float]] = {
    "gpt-5.6-luna": _LUNA,  # measured
    "gpt-5.6-terra": _LUNA,  # UNVERIFIED: assumed to share Luna's tokenizer
    "mock": _LUNA,  # the mock mirrors Luna so offline numbers have the same scale
}


def factor(model: str | None, kind: Kind = "text") -> float:
    return TOKEN_FACTOR.get(model or "", {}).get(kind, 1.0)


def count_text(text: str, model: str | None = None, kind: Kind = "text") -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN * factor(model, kind))


def count_json(obj: Any, model: str | None = None, kind: Kind = "text") -> int:
    return count_text(json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str), model, kind)
