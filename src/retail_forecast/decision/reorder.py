"""Reorder rule and stockout flag driven by the q90 forecast.

Periodic review, order-up-to policy: at each review the order brings the
inventory position (on hand + on order) up to the q90 demand over the
protection interval ``L + R`` (lead time + review period)::

    order = max(0, ceil(sum_{d=1..L+R} q90_d - on_hand - on_order))
"""
from __future__ import annotations

import numpy as np

# Guards ceil() against float noise such as 3.0000000001 -> 4.
_EPS = 1e-6


def _as_2d(q90: np.ndarray) -> np.ndarray:
    q = np.asarray(q90, dtype=np.float64)
    if q.ndim == 1:
        q = q[None, :]
    return np.nan_to_num(q, nan=0.0)


def reorder_quantity(q90: np.ndarray, on_hand, on_order, lead_time: int, review: int) -> np.ndarray:
    """Units to order per series; ``q90`` is ``[N, >= lead_time + review]`` (first column = next day)."""
    q = _as_2d(q90)
    h = int(lead_time) + int(review)
    if q.shape[1] < h:
        raise ValueError(f"q90 has {q.shape[1]} days, need lead_time + review = {h}")
    need = q[:, :h].sum(axis=1)
    pos = np.asarray(on_hand, dtype=np.float64) + np.asarray(on_order, dtype=np.float64)
    qty = np.ceil(need - pos - _EPS)
    return np.clip(qty, 0, None).astype(np.int64)


def stockout_flag(q90: np.ndarray, on_hand, lead_time: int) -> np.ndarray:
    """True where stock on hand is below the q90 demand over the lead time."""
    q = _as_2d(q90)
    L = int(lead_time)
    if q.shape[1] < L:
        raise ValueError(f"q90 has {q.shape[1]} days, need lead_time = {L}")
    return np.asarray(on_hand, dtype=np.float64) < q[:, :L].sum(axis=1)
