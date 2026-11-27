"""Simple baselines the LightGBM model has to beat."""
from __future__ import annotations

import numpy as np


def seasonal_naive(sales: np.ndarray, horizon: int, season: int = 7) -> np.ndarray:
    """Repeat the last ``season`` days (same weekday last week)."""
    last = sales[:, -season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last, reps)[:, :horizon].astype(np.float32)


def moving_average(sales: np.ndarray, horizon: int, window: int = 28) -> np.ndarray:
    m = sales[:, -window:].mean(axis=1, keepdims=True)
    return np.repeat(m, horizon, axis=1).astype(np.float32)


def seasonal_naive_interval(sales: np.ndarray, horizon: int, lo: float = 0.1, hi: float = 0.9,
                            season: int = 7, history: int = 364) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Seasonal naive point forecast with an empirical residual interval.

    Residuals ``y[t] - y[t - season]`` over the last ``history`` days give
    per-series quantiles that are added to the point forecast. This gives the
    baseline a fair safety-stock signal for the reorder simulation.
    """
    point = seasonal_naive(sales, horizon, season)
    h = sales[:, -(history + season):]
    resid = h[:, season:] - h[:, :-season]
    q_lo = np.quantile(resid, lo, axis=1)[:, None]
    q_hi = np.quantile(resid, hi, axis=1)[:, None]
    lower = np.clip(point + q_lo, 0, None)
    upper = np.clip(point + q_hi, 0, None)
    upper = np.maximum(upper, point)
    lower = np.minimum(lower, point)
    return lower.astype(np.float32), point, upper.astype(np.float32)
