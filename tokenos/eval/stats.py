"""Paired statistics shared by the eval CLI, the HTML report and the dashboard.

One implementation, so the change against the baseline printed in the terminal, written
to summary.csv and shown in the dashboard is the same number with the same interval.

The resampling unit is the task: repeats of one task are correlated, so they are summed
into one pair (baseline cost, other cost) per task before bootstrapping.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

BOOT_ITERS = 2000
SEED = 0


def paired_cost_change(
    base: Sequence[float], other: Sequence[float], iters: int = BOOT_ITERS, seed: int = SEED
) -> tuple[float, float, float] | None:
    """Relative change in total cost, other vs base, with a paired-bootstrap 95% CI.

    `base[i]` and `other[i]` are the costs of the same task. Returns (change, low, high),
    or None when the baseline cost nothing (no ratio exists).
    """
    b = np.asarray(base, dtype=float)
    o = np.asarray(other, dtype=float)
    if len(b) == 0 or len(b) != len(o) or b.sum() <= 0:
        return None
    point = float(o.sum() / b.sum() - 1)
    idx = np.random.default_rng(seed).integers(0, len(b), size=(iters, len(b)))
    bs, os_ = b[idx].sum(1), o[idx].sum(1)
    keep = bs > 0
    rel = np.sort(os_[keep] / bs[keep] - 1)
    if len(rel) == 0:
        return point, point, point
    return point, float(rel[int(0.025 * len(rel))]), float(rel[max(int(0.975 * len(rel)) - 1, 0)])


def mcnemar_exact(only_base: int, only_other: int) -> float:
    """Two-sided exact McNemar (binomial) p-value from the discordant pair counts."""
    n = only_base + only_other
    if n == 0:
        return 1.0
    k = min(only_base, only_other)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n)
