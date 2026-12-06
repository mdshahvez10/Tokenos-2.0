"""Tool-result compaction at ingestion time.

The raw result is stored as an artifact (never deleted, design decision 5). The
active context receives a projection that keeps scalar facts up to depth 2 and
points back to the raw artifact through an evidence reference.

TODO(future work): task-aware field selection and keep/summarize/externalize/expire.
"""

from __future__ import annotations

from typing import Any

_SCALAR = (str, int, float, bool, type(None))


def _project(value: Any, depth: int) -> Any:
    if isinstance(value, _SCALAR):
        return value
    if depth <= 0:
        return None
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            p = _project(v, depth - 1)
            if p is not None or isinstance(v, _SCALAR):
                out[k] = p
        return out
    if isinstance(value, list):
        if all(isinstance(v, _SCALAR) for v in value):
            return value
        return [p for p in (_project(v, depth - 1) for v in value) if p is not None]
    return str(value)


def compact_result(result: dict[str, Any], evidence_ref: str, depth: int = 2) -> dict[str, Any]:
    projected = _project(result, depth + 1)
    projected["_evidence_ref"] = evidence_ref
    return projected
