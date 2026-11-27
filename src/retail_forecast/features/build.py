"""Feature construction.

Every sales-derived feature for target day ``d`` uses only sales from day
``d - min_lag`` or earlier (``min_lag = 28``). That lets one model forecast
all 28 horizon days directly from the same cut-off, with no recursion and no
leakage. Price and calendar are treated as known in advance (planned prices
and the published calendar), as in the M5 competition.

Computation is done on the dense [series, day] matrix with cumulative sums,
which is much faster than pandas group-by rolling on 30k series.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.dataset import Dataset

CATEGORICAL = ["item_id", "dept_id", "cat_id", "store_id", "event_name_1", "event_type_1"]


@dataclass(frozen=True)
class FeatureSpec:
    min_lag: int = 28
    lags: tuple[int, ...] = (28, 35, 42, 56)
    windows: tuple[int, ...] = (7, 28, 56)

    @classmethod
    def from_config(cls, cfg) -> "FeatureSpec":
        f = cfg["features"]
        return cls(int(f["min_lag"]), tuple(f["lags"]), tuple(f["rolling_windows"]))

    @property
    def feature_names(self) -> list[str]:
        names = [f"lag_{k}" for k in self.lags]
        for w in self.windows:
            names += [f"rmean_{w}", f"rstd_{w}"]
        names += ["price", "price_change_1w", "price_rel_item", "price_rel_dept",
                  "wday", "week_of_month", "month", "day_of_month", "snap",
                  "event_name_1", "event_type_1", "has_event",
                  "item_id", "dept_id", "cat_id", "store_id",
                  "days_since_first_sale", "zero_share"]
        return names


def category_codes(meta: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Stable integer codes for identity features (sorted unique values)."""
    return {c: {v: i for i, v in enumerate(sorted(meta[c].unique()))}
            for c in ["item_id", "dept_id", "cat_id", "store_id"]}


def event_codes(calendar: pd.DataFrame) -> dict[str, dict[str, int]]:
    return {c: {v: i for i, v in enumerate(sorted(calendar[c].dropna().unique()))}
            for c in ["event_name_1", "event_type_1"]}


def _gather(mat: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """mat[:, cols] with NaN where col < 0 or col >= width. Result [series, len(cols)]."""
    out = np.full((mat.shape[0], len(cols)), np.nan, dtype=np.float32)
    ok = (cols >= 0) & (cols < mat.shape[1])
    out[:, ok] = mat[:, cols[ok]]
    return out


def first_sale_day(sales: np.ndarray) -> np.ndarray:
    """1-based day of first positive sale, or a huge number if none."""
    pos = sales > 0
    has = pos.any(axis=1)
    first = pos.argmax(axis=1) + 1
    return np.where(has, first, 10**9).astype(np.int64)


def build_features(ds: Dataset, days: np.ndarray, spec: FeatureSpec,
                   codes: dict | None = None, ev_codes: dict | None = None,
                   segmenter=None) -> pd.DataFrame:
    """Features for every series on each target day in ``days`` (1-based).

    Requires ``days.max() - spec.min_lag <= ds.last_day``. Returns a frame with
    ``n_series * len(days)`` rows ordered series-major, plus columns ``row``
    (series index), ``d`` and ``y`` (NaN when the target day is unknown).

    With a fitted ``segmenter`` (``ml.segmentation.Segmenter``) an extra column
    ``segment`` holds the K-means demand segment computed from the sales window
    ending at ``d - min_lag`` (NaN while that window is incomplete).
    """
    days = np.asarray(days, dtype=np.int64)
    if days.max() - spec.min_lag > ds.last_day:
        raise ValueError(f"day {days.max()} needs data to d_{days.max() - spec.min_lag}, "
                         f"have d_{ds.last_day}")
    if min(spec.lags) < spec.min_lag:
        raise ValueError("lags shorter than min_lag would leak")
    S = ds.sales.astype(np.float32)
    n, T = S.shape
    idx = days - 1                      # 0-based target columns
    feats: dict[str, np.ndarray] = {}

    for k in spec.lags:
        feats[f"lag_{k}"] = _gather(S, idx - k)

    # Rolling stats over the window ending at d - min_lag (inclusive).
    C = np.zeros((n, T + 1), dtype=np.float64)
    C[:, 1:] = np.cumsum(S, axis=1)
    C2 = np.zeros((n, T + 1), dtype=np.float64)
    C2[:, 1:] = np.cumsum(S.astype(np.float64) ** 2, axis=1)
    end = idx - spec.min_lag + 1         # exclusive end in C coordinates (= day d-min_lag)
    for w in spec.windows:
        start = end - w
        valid = start >= 0
        s_ = np.clip(start, 0, T)
        e_ = np.clip(end, 0, T)
        tot = C[:, e_] - C[:, s_]
        tot2 = C2[:, e_] - C2[:, s_]
        mean = tot / w
        var = np.maximum(tot2 / w - mean ** 2, 0.0)
        mean[:, ~valid] = np.nan
        var[:, ~valid] = np.nan
        feats[f"rmean_{w}"] = mean.astype(np.float32)
        feats[f"rstd_{w}"] = np.sqrt(var).astype(np.float32)

    # Prices (known in advance).
    P = ds.prices
    price = _gather(P, idx)
    prev = _gather(P, idx - 7)
    feats["price"] = price
    feats["price_change_1w"] = price / prev - 1.0
    Pf = np.nan_to_num(P, nan=0.0).astype(np.float64)
    pc = np.cumsum(Pf, axis=1)
    pn = np.cumsum(~np.isnan(P), axis=1)
    col = np.clip(idx, 0, P.shape[1] - 1)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN dept/day slices
        exp_mean = pc[:, col] / pn[:, col]
        feats["price_rel_item"] = (price / exp_mean).astype(np.float32)
        grp = ds.meta["store_id"] + "|" + ds.meta["dept_id"]
        dept_rel = np.full_like(price, np.nan)
        for _, rows in grp.groupby(grp).indices.items():
            dept_mean = np.nanmean(price[rows], axis=0) if len(rows) else np.nan
            dept_rel[rows] = price[rows] / dept_mean
        feats["price_rel_dept"] = dept_rel

    # Calendar.
    cal = ds.calendar.iloc[np.clip(idx, 0, len(ds.calendar) - 1)]
    if idx.max() >= len(ds.calendar):
        raise ValueError("target day beyond calendar")
    dates = pd.DatetimeIndex(cal["date"])
    ev = ev_codes or event_codes(ds.calendar)
    per_day = {
        "wday": cal["wday"].to_numpy(),
        "week_of_month": (dates.day.to_numpy() - 1) // 7 + 1,
        "month": dates.month.to_numpy(),
        "day_of_month": dates.day.to_numpy(),
        "event_name_1": cal["event_name_1"].map(ev["event_name_1"]).to_numpy(dtype=float),
        "event_type_1": cal["event_type_1"].map(ev["event_type_1"]).to_numpy(dtype=float),
        "has_event": cal["event_name_1"].notna().to_numpy().astype(float),
    }
    for name, v in per_day.items():
        feats[name] = np.broadcast_to(v.astype(np.float32), (n, len(days)))
    snap = np.zeros((n, len(days)), dtype=np.float32)
    for st in ds.meta["state_id"].unique():
        colname = f"snap_{st}"
        if colname in cal:
            rows = (ds.meta["state_id"] == st).to_numpy()
            snap[rows] = cal[colname].to_numpy(dtype=np.float32)
    feats["snap"] = snap

    # Identity.
    codes = codes or category_codes(ds.meta)
    for c in ["item_id", "dept_id", "cat_id", "store_id"]:
        v = ds.meta[c].map(codes[c]).to_numpy(dtype=float)  # unseen -> NaN
        feats[c] = np.broadcast_to(v[:, None].astype(np.float32), (n, len(days)))

    # Lifecycle, using only sales up to d - min_lag.
    known_end = idx - spec.min_lag      # 0-based last known column for each target day
    fs = first_sale_day(S)              # true first sale; only used when it is already known
    fs_known = fs[:, None] - 1 <= known_end[None, :]
    feats["days_since_first_sale"] = np.where(
        fs_known, (days[None, :] - fs[:, None]).astype(np.float32), np.nan).astype(np.float32)
    Z = np.zeros((n, T + 1), dtype=np.int32)
    Z[:, 1:] = np.cumsum(S == 0, axis=1)
    e_ = np.clip(known_end + 1, 0, T)
    s_ = np.clip(fs - 1, 0, T)
    zeros = Z[:, e_] - Z[np.arange(n), s_][:, None]
    span = (known_end[None, :] + 1) - (fs[:, None] - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        feats["zero_share"] = np.where(fs_known, zeros / np.maximum(span, 1), np.nan).astype(np.float32)

    y = _gather(S, idx)
    out = {name: np.ascontiguousarray(feats[name]).reshape(-1) for name in spec.feature_names}
    if segmenter is not None:
        # window ends at d - min_lag: same leakage rule as every other sales feature
        out["segment"] = segmenter.codes_at(S, days - spec.min_lag).astype(np.float32).reshape(-1)
    out["row"] = np.repeat(np.arange(n), len(days))
    out["d"] = np.tile(days, n)
    out["y"] = y.reshape(-1)
    return pd.DataFrame(out)


def exclusion_mask(meta: pd.DataFrame, rows: np.ndarray, d: np.ndarray,
                   exclude: pd.DataFrame | None) -> np.ndarray:
    """True for (series row, day) pairs listed in ``exclude`` (columns ``id, d``)."""
    if exclude is None or not len(exclude):
        return np.zeros(len(rows), dtype=bool)
    pos = pd.Index(meta["id"].astype(str)).get_indexer(exclude["id"].astype(str))
    ok = pos >= 0
    span = int(max(int(np.max(d)) if len(d) else 0, int(exclude["d"].max()))) + 1
    bad = pos[ok].astype(np.int64) * span + exclude["d"].to_numpy()[ok].astype(np.int64)
    return np.isin(rows.astype(np.int64) * span + d.astype(np.int64), bad)


def training_rows(ds: Dataset, cutoff: int, spec: FeatureSpec, window: int | None,
                  codes: dict | None = None, ev_codes: dict | None = None,
                  exclude: pd.DataFrame | None = None, segmenter=None) -> pd.DataFrame:
    """Labelled rows for days up to ``cutoff``: skips pre-launch days and days with no price.

    ``exclude`` (columns ``id, d``, e.g. anomalous item-days) drops those rows as training
    targets only; their sales still feed the lag/rolling features of later days.
    """
    first_possible = max(spec.min_lag + max(spec.windows), max(spec.lags)) + 1
    start = first_possible if window is None else max(first_possible, cutoff - window + 1)
    if start > cutoff:
        raise ValueError(f"not enough history: need > {first_possible} days, cut-off d_{cutoff}")
    ds_c = ds.truncate(cutoff)
    df = build_features(ds_c, np.arange(start, cutoff + 1), spec, codes, ev_codes, segmenter)
    fs = first_sale_day(ds_c.sales)
    rows, d = df["row"].to_numpy(), df["d"].to_numpy()
    keep = (d >= fs[rows]) & df["price"].notna().to_numpy()
    if exclude is not None and len(exclude):
        keep &= ~exclusion_mask(ds.meta, rows, d, exclude)
    return df[keep].reset_index(drop=True)
