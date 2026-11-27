"""Live forecast error once actuals arrive.

Each day, the horizon-1 forecast made the day before is compared with the
day's actual sales. Per store we keep the sums needed to rebuild any rolling
metric (``daily_error``), and roll them up into WAPE over 7 and 28 days and
q10-q90 interval coverage over 28 days (``monitoring``).

WAPE uses the point (Tweedie) forecast, the same one scored in the backtest.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def daily_error_rows(date: dt.date, meta: pd.DataFrame, actual: np.ndarray,
                     prev_forecast: pd.DataFrame) -> pd.DataFrame:
    """Per-store error of the previous run's horizon-1 forecast for ``date``.

    ``meta``: one row per series (``store_id``, ``item_id``), aligned with ``actual`` [N].
    ``prev_forecast``: rows of the ``forecasts`` table for target ``date``
    (``store_id, item_id, point, q10, q90, model_version``). Series without a
    forecast are left out. Returns columns of the ``daily_error`` table.
    """
    cols = ["date", "store_id", "abs_error", "actual", "n", "n_covered", "model_version"]
    if prev_forecast is None or prev_forecast.empty:
        return pd.DataFrame(columns=cols)
    act = pd.DataFrame({"store_id": meta["store_id"].to_numpy(), "item_id": meta["item_id"].to_numpy(),
                        "actual": np.asarray(actual, dtype=np.float64)})
    df = act.merge(prev_forecast, on=["store_id", "item_id"], how="inner")
    if df.empty:
        return pd.DataFrame(columns=cols)
    df["abs_error"] = (df["actual"] - df["point"].astype(float)).abs()
    df["covered"] = (df["actual"] >= df["q10"].astype(float)) & (df["actual"] <= df["q90"].astype(float))
    version = (df["model_version"].dropna().mode().iloc[0]
               if "model_version" in df and df["model_version"].notna().any() else None)
    out = df.groupby("store_id", sort=True).agg(
        abs_error=("abs_error", "sum"), actual=("actual", "sum"),
        n=("actual", "size"), n_covered=("covered", "sum")).reset_index()
    out["date"] = date
    out["n"] = out["n"].astype(int)
    out["n_covered"] = out["n_covered"].astype(int)
    out["abs_error"] = out["abs_error"].astype(float)
    out["actual"] = out["actual"].astype(float)
    out["model_version"] = version
    return out[cols]


def _ratio(num: float, den: float) -> float | None:
    return float(num / den) if den > 0 else None


def rolling_metrics(daily_error: pd.DataFrame, date: dt.date) -> dict:
    """WAPE over the 7 and 28 days ending ``date`` and coverage over 28 days, all stores pooled.

    ``daily_error`` holds rows of the ``daily_error`` table (any date range).
    Windows are calendar-based: missing days simply contribute nothing.
    """
    if daily_error is None or daily_error.empty:
        return {"wape_7d": None, "wape_28d": None, "coverage_28d": None}
    dates = pd.to_datetime(daily_error["date"]).dt.date
    out = {}
    for name, days in (("7d", 7), ("28d", 28)):
        start = date - dt.timedelta(days=days - 1)
        w = daily_error[(dates >= start) & (dates <= date)]
        out[f"wape_{name}"] = _ratio(w["abs_error"].sum(), w["actual"].sum())
        if name == "28d":
            out["coverage_28d"] = _ratio(float(w["n_covered"].sum()), float(w["n"].sum()))
    return out
