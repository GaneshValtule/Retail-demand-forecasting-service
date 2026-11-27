"""Per-product inventory state with lost-sales accounting.

Shared by the offline simulation and the live daily pipeline. The only state
is ``on_hand`` and ``pending`` (orders in transit), so it can be saved to a
JSON file after each day and restored the next.

Timing convention for a day ``t``:

1. ``receive(t)``  - orders with arrival day ``t`` land at the start of the day;
2. ``consume(demand_t)`` - sales = min(on_hand, demand), the rest is lost
   (no backorders);
3. ``place(t, qty, L)`` - an order placed at the end of day ``t`` arrives at
   the start of day ``t + L``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DayStats:
    demand: np.ndarray       # [N] demand of the day
    met: np.ndarray          # [N] units sold = min(on_hand_before, demand)
    lost: np.ndarray         # [N] demand - met
    stockout: np.ndarray     # [N] bool, demand > on_hand_before (implies demand > 0)
    on_hand_end: np.ndarray  # [N] stock left at the end of the day

    @property
    def n_stockouts(self) -> int:
        return int(self.stockout.sum())


@dataclass
class Inventory:
    on_hand: np.ndarray
    pending: list[tuple[int, np.ndarray]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.on_hand = np.asarray(self.on_hand, dtype=np.float64).copy()
        self.pending = [(int(d), np.asarray(q, dtype=np.float64)) for d, q in self.pending]

    @property
    def n_series(self) -> int:
        return len(self.on_hand)

    @classmethod
    def initial(cls, sales: np.ndarray, days_of_cover: float, window: int = 28) -> "Inventory":
        """Starting stock = ceil(days_of_cover * mean daily sales over the last ``window`` days)."""
        recent = np.asarray(sales, dtype=np.float64)[:, -window:]
        mean = np.nan_to_num(np.nanmean(recent, axis=1), nan=0.0) if recent.shape[1] else \
            np.zeros(recent.shape[0])
        return cls(on_hand=np.ceil(float(days_of_cover) * mean - 1e-9).clip(0, None))

    @property
    def on_order(self) -> np.ndarray:
        out = np.zeros(self.n_series, dtype=np.float64)
        for _, q in self.pending:
            out += q
        return out

    def receive(self, day: int) -> np.ndarray:
        """Add orders due by ``day`` (normally exactly ``day``) to stock; returns units received."""
        got = np.zeros(self.n_series, dtype=np.float64)
        keep = []
        for arrival, q in self.pending:
            if arrival <= day:
                got += q
            else:
                keep.append((arrival, q))
        self.pending = keep
        self.on_hand = self.on_hand + got
        return got

    def consume(self, demand: np.ndarray) -> DayStats:
        d = np.clip(np.nan_to_num(np.asarray(demand, dtype=np.float64), nan=0.0), 0, None)
        before = self.on_hand
        met = np.minimum(before, d)
        lost = d - met
        stockout = d > before
        self.on_hand = before - met
        return DayStats(demand=d, met=met, lost=lost, stockout=stockout, on_hand_end=self.on_hand.copy())

    def place(self, day: int, qty: np.ndarray, lead_time: int) -> None:
        q = np.asarray(qty, dtype=np.float64)
        if q.shape != self.on_hand.shape:
            raise ValueError(f"order shape {q.shape} != inventory shape {self.on_hand.shape}")
        if (q > 0).any():
            self.pending.append((int(day) + int(lead_time), q.copy()))

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {"on_hand": self.on_hand.tolist(),
                "pending": [{"arrival_day": int(d), "qty": q.tolist()} for d, q in self.pending]}

    @classmethod
    def from_dict(cls, d: dict) -> "Inventory":
        return cls(on_hand=np.asarray(d["on_hand"], dtype=np.float64),
                   pending=[(int(p["arrival_day"]), np.asarray(p["qty"], dtype=np.float64))
                            for p in d.get("pending", [])])
