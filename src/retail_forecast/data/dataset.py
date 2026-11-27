"""In-memory dataset: a dense series x day sales matrix plus aligned prices and calendar.

Day numbers follow the M5 convention: day ``d`` is 1-based (``d_1`` is
2011-01-29). Column ``j`` of :attr:`Dataset.sales` holds day ``d = j + 1``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

ID_COLS = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]


@dataclass
class Dataset:
    meta: pd.DataFrame          # one row per series, columns ID_COLS, RangeIndex
    sales: np.ndarray           # float32 [n_series, last_day]
    prices: np.ndarray          # float32 [n_series, n_calendar_days], NaN = not on sale
    calendar: pd.DataFrame      # one row per day, column "d" (int) and "date"

    @property
    def n_series(self) -> int:
        return self.sales.shape[0]

    @property
    def last_day(self) -> int:
        return self.sales.shape[1]

    @property
    def n_calendar_days(self) -> int:
        return len(self.calendar)

    def truncate(self, last_day: int) -> "Dataset":
        """View of the data known at the end of ``last_day``."""
        if last_day > self.last_day:
            raise ValueError(f"cannot truncate to day {last_day}; data ends at {self.last_day}")
        if last_day < 1:
            raise ValueError(f"cannot truncate to day {last_day}; days start at 1")
        return replace(self, sales=self.sales[:, :last_day])

    def subset(self, mask: np.ndarray) -> "Dataset":
        idx = np.flatnonzero(mask)
        return replace(
            self,
            meta=self.meta.iloc[idx].reset_index(drop=True),
            sales=self.sales[idx],
            prices=self.prices[idx],
        )

    def date_of(self, d: int | np.ndarray):
        d = np.asarray(d)
        if np.any(d < 1) or np.any(d > len(self.calendar)):
            raise IndexError(f"day(s) outside calendar 1..{len(self.calendar)}")
        return self.calendar["date"].to_numpy()[d - 1]

    def day_of(self, date) -> int:
        date = pd.Timestamp(date)
        hits = np.flatnonzero(self.calendar["date"].to_numpy() == np.datetime64(date))
        if len(hits) == 0:
            raise KeyError(f"date {date.date()} not in calendar")
        return int(hits[0]) + 1


def positions(values, index: pd.Index) -> np.ndarray:
    """Position of every value in ``index`` (unique), -1 where absent.

    Categorical input is resolved through its (few) categories, so mapping
    millions of long-format rows costs one integer gather.
    """
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    if isinstance(s.dtype, pd.CategoricalDtype):
        cat_pos = index.get_indexer(s.cat.categories.astype(str))
        codes = s.cat.codes.to_numpy()
        return np.where(codes >= 0, cat_pos[codes], -1)
    return index.get_indexer(s.astype(str))


def daily_price_matrix(meta: pd.DataFrame, prices: pd.DataFrame, calendar: pd.DataFrame) -> np.ndarray:
    """Expand weekly ``sell_prices`` rows into a [series, day] matrix."""
    weeks = calendar["wm_yr_wk"].to_numpy()
    week_codes, week_idx = np.unique(weeks, return_inverse=True)
    weekly = np.full((len(meta), len(week_codes)), np.nan, dtype=np.float32)
    if len(prices):
        # (store, item) -> series row, via small integer codes instead of string keys
        stores = pd.Index(pd.unique(meta["store_id"].astype(str)))
        items = pd.Index(pd.unique(meta["item_id"].astype(str)))
        lookup = np.full(len(stores) * len(items), -1, dtype=np.int64)
        lookup[positions(meta["store_id"], stores) * len(items)
               + positions(meta["item_id"], items)] = np.arange(len(meta))
        s = positions(prices["store_id"], stores)
        i = positions(prices["item_id"], items)
        ok = (s >= 0) & (i >= 0)
        rows = np.full(len(prices), -1, dtype=np.int64)
        rows[ok] = lookup[s[ok] * len(items) + i[ok]]
        wk = prices["wm_yr_wk"].to_numpy()
        cols = np.searchsorted(week_codes, wk).clip(0, len(week_codes) - 1)
        keep = (rows >= 0) & (week_codes[cols] == wk)
        weekly[rows[keep], cols[keep]] = prices["sell_price"].to_numpy(dtype=np.float32)[keep]
    return weekly[:, week_idx]


def fill_sales(out: np.ndarray, meta_index: pd.Index, long: pd.DataFrame) -> None:
    """Write long rows (id, d, sales) into ``out`` [series, day] in place."""
    if not len(long):
        return
    rows = positions(long["id"], meta_index)
    if (rows < 0).any():
        bad = long["id"].astype(str).to_numpy()[rows < 0][:3].tolist()
        raise ValueError(f"sales rows reference series missing from meta, e.g. {bad}")
    d = long["d"].to_numpy().astype(np.int64)
    if d.min() < 1 or d.max() > out.shape[1]:
        raise ValueError(f"sales rows hold days outside 1..{out.shape[1]}")
    out[rows, d - 1] = long["sales"].to_numpy(dtype=np.float32)


def sales_long_to_matrix(meta: pd.DataFrame, long: pd.DataFrame, last_day: int) -> np.ndarray:
    """Pivot long rows (id, d, sales) into a dense [series, last_day] matrix (NaN = no row)."""
    out = np.full((len(meta), last_day), np.nan, dtype=np.float32)
    fill_sales(out, pd.Index(meta["id"].astype(str)), long)
    return out
