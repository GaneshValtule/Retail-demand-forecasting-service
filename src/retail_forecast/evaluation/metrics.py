"""Accuracy metrics: WRMSSE (official M5), WAPE and interval coverage."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

# The 12 M5 aggregation levels, from the whole company down to product-store.
LEVELS: list[tuple[str, list[str]]] = [
    ("total", []),
    ("state", ["state_id"]),
    ("store", ["store_id"]),
    ("category", ["cat_id"]),
    ("department", ["dept_id"]),
    ("state_category", ["state_id", "cat_id"]),
    ("state_department", ["state_id", "dept_id"]),
    ("store_category", ["store_id", "cat_id"]),
    ("store_department", ["store_id", "dept_id"]),
    ("item", ["item_id"]),
    ("item_state", ["item_id", "state_id"]),
    ("item_store", ["item_id", "store_id"]),
]


def wape(y_true, y_pred) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    denom = np.abs(y_true).sum()
    return float(np.abs(y_true - y_pred).sum() / denom) if denom > 0 else float("nan")


def coverage(y_true, lo, hi) -> float:
    """Share of actuals inside the closed interval ``[lo, hi]``."""
    y_true = np.asarray(y_true, dtype=np.float64)
    if y_true.size == 0:
        return float("nan")
    return float(np.mean((y_true >= np.asarray(lo)) & (y_true <= np.asarray(hi))))


def _aggregation_matrix(meta: pd.DataFrame, cols: list[str]) -> sp.csr_matrix:
    n = len(meta)
    if not cols:
        codes = np.zeros(n, dtype=np.int64)
        g = 1
    else:
        codes = meta.groupby(cols, sort=True).ngroup().to_numpy()
        g = int(codes.max()) + 1
    return sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(g, n))


class WRMSSE:
    """Weighted root mean squared scaled error over the 12 M5 levels.

    * Scale: mean squared one-step naive error of each (aggregated) series over
      its training history, starting from its first non-zero sale.
    * Weight: dollar sales (units x sell price) over the last 28 training days,
      normalised within each level. Each of the 12 levels counts 1/12.

    ``train_prices`` may extend past the training days (the full calendar price
    matrix); only columns of the last ``weight_days`` training days are used.

    With fewer than ten stores the store/state levels collapse, so only scores
    on the full hierarchy and the final 28 days are comparable to the M5
    leaderboard.
    """

    def __init__(self, meta: pd.DataFrame, train_sales: np.ndarray, train_prices: np.ndarray,
                 weight_days: int = 28):
        T = train_sales.shape[1]
        if T < 2:
            raise ValueError("WRMSSE needs at least two training days")
        weight_days = min(weight_days, T)
        meta = meta.reset_index(drop=True)
        sales = np.nan_to_num(np.asarray(train_sales, dtype=np.float64))
        last = sales[:, T - weight_days:]
        price = np.nan_to_num(np.asarray(train_prices, dtype=np.float64)[:, T - weight_days:T])
        if price.shape != last.shape:
            raise ValueError("train_prices must cover the last weight_days training days")
        dollars = (last * price).sum(axis=1)
        self.levels = []
        for name, cols in LEVELS:
            A = _aggregation_matrix(meta, cols)
            scale = self._scales(np.asarray(A @ sales))
            w = np.asarray(A @ dollars).ravel()
            # Series with no usable history get zero weight instead of an infinite
            # error; the remaining weights are renormalised so each level sums to 1.
            bad = ~np.isfinite(scale) | (scale <= 0)
            w = np.where(bad, 0.0, w)
            if w.sum() > 0:
                w = w / w.sum()
            elif (~bad).any():
                w = np.where(bad, 0.0, 1.0 / (~bad).sum())
            scale = np.where(bad, 1.0, scale)
            self.levels.append((name, A, scale, w))

    @staticmethod
    def _scales(agg: np.ndarray) -> np.ndarray:
        """Mean squared one-step naive error from each row's first non-zero value.

        Official M5 denominator: ``1/(n-1) * sum_{t=2..n} (Y_t - Y_{t-1})^2`` where
        ``t = 1`` is the first day with non-zero sales. NaN when undefined.
        """
        n, T = agg.shape
        nz = agg != 0
        has = nz.any(axis=1)
        first = np.where(has, nz.argmax(axis=1), T)
        d2 = np.diff(agg, axis=1) ** 2                      # diff j: day j -> j+1
        use = np.arange(T - 1)[None, :] >= first[:, None]
        cnt = use.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(cnt > 0, (d2 * use).sum(axis=1) / cnt, np.nan)

    def score(self, y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, dict[str, float]]:
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        if y_true.shape != y_pred.shape:
            raise ValueError(f"shape mismatch {y_true.shape} vs {y_pred.shape}")
        if np.isnan(y_pred).any() or np.isnan(y_true).any():
            raise ValueError("NaN in y_true or y_pred")
        err = y_true - y_pred
        per_level = {}
        for name, A, scale, w in self.levels:
            e = np.asarray(A @ err)
            rmsse = np.sqrt(np.mean(e ** 2, axis=1) / scale)
            per_level[name] = float(np.sum(w * rmsse))
        return float(np.mean(list(per_level.values()))), per_level
