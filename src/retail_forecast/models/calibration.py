"""Interval calibration for the q10-q90 range.

Quantile models on intermittent count data give ranges whose empirical
coverage is usually too high: actuals are small integers, the lower bound is
often exactly 0 and every zero-sale day then counts as covered. The fix here is
one scale factor per tail, applied around the median::

    lo' = max(0, q50 - s_lo * (q50 - q10))
    hi' = q50 + s_hi * (q90 - q50)

Both are fitted on a calibration window (the days before the training cut-off,
never the forecast window):

1. ``s_lo``: smallest factor whose lower miss rate ``P(y < lo')`` stays within
   the nominal ``(1 - target) / 2``. On zero-heavy data this is usually 1: any
   ``s_lo < 1`` lifts a zero lower bound above 0 and excludes every zero-sale
   day at once, so the lower tail is left alone.
2. ``s_hi``: smallest factor whose total coverage of ``[lo', hi']`` reaches
   ``target``. The upper bound absorbs whatever the discrete lower tail cannot.

``s < 1`` narrows a tail, ``s > 1`` widens it. Quantile order is preserved
for any non-negative factors.
"""
from __future__ import annotations

import numpy as np

S_MIN, S_MAX = 0.1, 5.0


def apply_interval_scale(lo: np.ndarray, mid: np.ndarray, hi: np.ndarray,
                         s_lo: float, s_hi: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    s_hi = s_lo if s_hi is None else s_hi
    lo = np.asarray(lo, dtype=np.float64)
    mid = np.asarray(mid, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    new_lo = np.minimum(np.clip(mid - s_lo * (mid - lo), 0.0, None), mid)
    new_hi = np.maximum(mid + s_hi * (hi - mid), mid)
    return new_lo, new_hi


def _smallest(fn, target: float, iters: int = 40) -> float:
    """Smallest s in [S_MIN, S_MAX] with fn(s) >= target, fn non-decreasing."""
    a, b = S_MIN, S_MAX
    if fn(a) >= target:
        return a
    if fn(b) < target:
        return b
    for _ in range(iters):  # invariant: fn(a) < target <= fn(b)
        m = 0.5 * (a + b)
        if fn(m) >= target:
            b = m
        else:
            a = m
    return b


def fit_interval_scale(y: np.ndarray, lo: np.ndarray, mid: np.ndarray, hi: np.ndarray,
                       target: float = 0.8) -> tuple[dict, dict]:
    """Fit ``{"lo": s_lo, "hi": s_hi}`` on calibration rows (see module docs).

    Returns ``(scales, info)``; info holds coverage and tail miss rates before
    and after on the calibration rows.
    """
    y, lo, mid, hi = (np.asarray(a, dtype=np.float64).ravel() for a in (y, lo, mid, hi))
    ok = np.isfinite(y) & np.isfinite(lo) & np.isfinite(mid) & np.isfinite(hi)
    y, lo, mid, hi = y[ok], lo[ok], mid[ok], hi[ok]
    if len(y) == 0:
        return {"lo": 1.0, "hi": 1.0}, {"n": 0}
    tail = (1.0 - target) / 2.0

    def stats(s_lo, s_hi):
        a, b = apply_interval_scale(lo, mid, hi, s_lo, s_hi)
        below, above = float(np.mean(y < a)), float(np.mean(y > b))
        return {"coverage": 1.0 - below - above, "below": below, "above": above}

    # Lower bound: the further it moves down (larger s), the fewer misses below.
    s_lo = _smallest(lambda s: 1.0 - stats(s, 1.0)["below"], 1.0 - tail)
    s_hi = _smallest(lambda s: stats(s_lo, s)["coverage"], target)
    raw, cal = stats(1.0, 1.0), stats(s_lo, s_hi)
    info = {"n": int(len(y)),
            "coverage_raw": raw["coverage"], "below_raw": raw["below"], "above_raw": raw["above"],
            "coverage_calibrated": cal["coverage"], "below_calibrated": cal["below"],
            "above_calibrated": cal["above"]}
    return {"lo": float(s_lo), "hi": float(s_hi)}, info
