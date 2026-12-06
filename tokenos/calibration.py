"""Learn token-estimate corrections from logged provider usage.

Every LLM call stores the planned tokens per prompt part (`breakdown`) and the
tokens the provider actually counted. For one model, a least-squares fit over
recent calls *made by the current controller* gives multipliers on the static factors in
`tokenos.tokens` (older calls were planned with other factors and would skew the fit):

    actual - (system + task)  ~=  schema_mult * planned_schema + trajectory_mult * planned_trajectory

The cache planner uses them so its threshold decisions are made in the provider's
real tokens, and they keep improving as runs accumulate. With fewer than
MIN_ROWS calls, or a degenerate fit, the multipliers stay at 1.0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from tokenos import CONTROLLER_VERSION

MIN_ROWS = 12
WINDOW = 400
# The static factors are already measured on Luna, so a correction should be small. A fit outside
# this band means mixed or bad data, and is ignored rather than trusted.
CLAMP = (0.8, 1.25)
_TTL_S = 60.0
_cache: dict[str, tuple[float, Calibration]] = {}


@dataclass(frozen=True)
class Calibration:
    schema: float = 1.0
    trajectory: float = 1.0
    rows: int = 0
    max_abs_error: float | None = None

    def real_first_prompt(self, text_tokens: int, schema_tokens: int) -> int:
        return round(text_tokens + self.schema * schema_tokens)

    def as_event(self) -> dict:
        return {
            "schema_mult": round(self.schema, 3),
            "trajectory_mult": round(self.trajectory, 3),
            "rows": self.rows,
            "max_abs_error": self.max_abs_error,
        }


def fit(rows: list[tuple[int, int, int, int]]) -> Calibration:
    """rows: (text_tokens, schema_tokens, trajectory_tokens, actual_input_tokens) in planned units."""
    if len(rows) < MIN_ROWS:
        return Calibration(rows=len(rows))
    # Two-variable least squares by the normal equations.
    sss = sum(s * s for _, s, _, _ in rows)
    stt = sum(t * t for _, _, t, _ in rows)
    sst = sum(s * t for _, s, t, _ in rows)
    sy = sum(s * (y - x) for x, s, _, y in rows)
    ty = sum(t * (y - x) for x, _, t, y in rows)
    det = sss * stt - sst * sst
    if det <= 0 or stt == 0:
        return Calibration(rows=len(rows))
    a = (sy * stt - ty * sst) / det
    b = (ty * sss - sy * sst) / det
    if not (CLAMP[0] <= a <= CLAMP[1] and CLAMP[0] <= b <= CLAMP[1]):
        return Calibration(rows=len(rows))
    err = max(abs(x + a * s + b * t - y) for x, s, t, y in rows)
    return Calibration(schema=a, trajectory=b, rows=len(rows), max_abs_error=round(err, 1))


def learn(store, model: str) -> Calibration:  # noqa: ANN001
    """Fit from the store's recent calls for `model`, cached for a minute."""
    hit = _cache.get(model)
    if hit and time.monotonic() - hit[0] < _TTL_S:
        return hit[1]
    rows = []
    for u in store.recent_usage(model, WINDOW, controller_version=CONTROLLER_VERSION):
        b = u.get("breakdown") or {}
        if u.get("retry") or not u.get("input_tokens") or "tool_schema" not in b:
            continue
        rows.append(
            (b.get("system", 0) + b.get("task", 0), b.get("tool_schema", 0), b.get("trajectory", 0), u["input_tokens"])
        )
    cal = fit(rows)
    if cal.rows >= MIN_ROWS:  # cache only a usable fit, so early runs keep re-checking as data arrives
        _cache[model] = (time.monotonic(), cal)
    return cal


def clear_cache() -> None:
    _cache.clear()
