"""Data drift: population stability index (PSI) of sales and prices.

The reference distribution is the live model's training window (the last 365
days before its cut-off); the current distribution is the most recent 28 days.

* Sales are counts, so they use fixed bins ``[0,1) [1,2) [2,3) [3,5) [5,10)
  [10,20) [20,inf)``; quantile bins would collapse on the mass at zero.
* Prices use bins at the reference deciles (open-ended outer bins), so the
  reference spreads evenly and any shift shows up.

Only series-days where the product has a price (is on sale) are counted, so
products launched mid-window do not register as a jump in zero sales.
"""
from __future__ import annotations

import numpy as np

from ..data.dataset import Dataset

SALES_BINS = np.array([0, 1, 2, 3, 5, 10, 20, np.inf], dtype=np.float64)
EPS = 1e-4  # floor for empty-bin shares, keeps log() finite


def psi(reference, current, bins) -> float:
    """PSI = sum((cur - ref) * ln(cur / ref)) over bins of the share of values per bin.

    ``bins`` are bin edges (``np.histogram`` style; the outer edges may be
    ``-inf``/``inf``). Empty bins get a share of ``EPS``. Returns NaN when
    either sample is empty.
    """
    ref = np.asarray(reference, dtype=np.float64).ravel()
    cur = np.asarray(current, dtype=np.float64).ravel()
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return float("nan")
    edges = np.asarray(bins, dtype=np.float64)
    # np.histogram rejects infinite edges: bucket by searchsorted instead.
    n_bins = len(edges) - 1
    r = np.bincount(np.clip(np.searchsorted(edges, ref, side="right") - 1, 0, n_bins - 1),
                    minlength=n_bins) / len(ref)
    c = np.bincount(np.clip(np.searchsorted(edges, cur, side="right") - 1, 0, n_bins - 1),
                    minlength=n_bins) / len(cur)
    r = np.maximum(r, EPS)
    c = np.maximum(c, EPS)
    return float(np.sum((c - r) * np.log(c / r)))


def quantile_bins(reference, n: int = 10) -> np.ndarray:
    """Edges at the reference quantiles, outer edges open; duplicate edges dropped."""
    ref = np.asarray(reference, dtype=np.float64).ravel()
    ref = ref[np.isfinite(ref)]
    if len(ref) == 0:
        return np.array([-np.inf, np.inf])
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, n + 1)[1:-1]))
    return np.concatenate([[-np.inf], inner, [np.inf]])


def status_of(value: float, thresholds: dict) -> str:
    if value is None or not np.isfinite(value):
        return "ok"
    if value >= float(thresholds.get("psi_critical", 0.25)):
        return "critical"
    if value >= float(thresholds.get("psi_warning", 0.10)):
        return "warning"
    return "ok"


def _window(ds: Dataset, window: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Sales and prices for days ``window[0]..window[1]`` (inclusive, 1-based), on-sale only."""
    lo, hi = max(1, int(window[0])), min(int(window[1]), ds.last_day)
    if hi < lo:
        return np.empty(0), np.empty(0)
    sales = ds.sales[:, lo - 1:hi]
    prices = ds.prices[:, lo - 1:hi]
    on_sale = np.isfinite(prices)
    return sales[on_sale], prices[on_sale]


def drift_report(ds: Dataset, ref_window: tuple[int, int], cur_window: tuple[int, int],
                 thresholds: dict) -> list[dict]:
    """PSI of sales and price, current window vs reference window.

    ``thresholds`` is ``cfg["mlops"]["monitoring"]`` (``psi_warning``, ``psi_critical``).
    """
    ref_sales, ref_price = _window(ds, ref_window)
    cur_sales, cur_price = _window(ds, cur_window)
    out = []
    for feature, ref, cur, bins in (
            ("sales", ref_sales, cur_sales, SALES_BINS),
            ("price", ref_price, cur_price, quantile_bins(ref_price))):
        value = psi(ref, cur, bins)
        out.append({"feature": feature, "psi": None if not np.isfinite(value) else value,
                    "status": status_of(value, thresholds)})
    return out
