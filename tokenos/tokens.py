"""Token estimation.

UNVERIFIED: this is a ~4 characters/token heuristic, not the provider tokenizer.
It is used only for *planning* (fitting items into budgets). Every number the
ledger and the reports rely on comes from the provider's usage block.
TODO(v0.2): plug in a provider tokenizer when one is available offline.
"""

from __future__ import annotations

import json
import math
from typing import Any

CHARS_PER_TOKEN = 4.0


def count_text(text: str) -> int:
    if not text:
        return 0
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def count_json(obj: Any) -> int:
    return count_text(json.dumps(obj, separators=(",", ":"), sort_keys=True, default=str))
