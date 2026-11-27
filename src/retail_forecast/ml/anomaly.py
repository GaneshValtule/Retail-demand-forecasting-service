"""Anomaly detection on each day's load, before the day reaches training.

Item-days
---------
An Isolation Forest (``contamination`` = ``ml.anomaly.contamination``) is fitted
on item-day features of the ``ml.anomaly.history_days`` days up to ``end_day``
and only scores later days (``d > end_day``), so a day is never judged by a
model that has seen it. Features of item-day ``(i, d)`` use day ``d``'s sales
and the 28 days before it:

* ``log_sales``       log1p(sales_d)
* ``log_ratio_28``    log((sales_d + 1) / (mean of d-28..d-1 + 1))
* ``z_28``            (sales_d - mean_28) / (std_28 + 1)
* ``log_ratio_wday``  log((sales_d + 1) / (mean of d-7, d-14, d-21, d-28 + 1))
* ``price_change``    price_d / price_{d-7} - 1 (0 when unknown)

Isolation Forest ranks how unusual a row is; to keep the flags actionable an
item-day is only flagged when, in addition, the series has sold for at least 28
days, is on sale, and the day deviates from ``expected`` (the trailing 28-day
mean) by at least ``min_abs_dev`` units and a factor ``min_ratio`` (in either
direction). ``score`` is ``-score_samples`` (higher = more unusual).

Store-days
----------
A robust check on store totals: ``r = log((sales + 1) / (expected + 1))`` with
``expected`` = mean of the same weekday over the previous four weeks; the
median and MAD of ``r`` over the fit window give a robust z-score, flagged
above ``store_threshold`` (twice that on calendar event days, which are known
to be unusual). A store has only ``history_days`` points, too few for an
Isolation Forest.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from ..data.dataset import Dataset
from ..features.build import first_sale_day
from ._common import ml_cfg

log = logging.getLogger(__name__)

TRAIL = 28
ITEM_FEATURES = ["log_sales", "log_ratio_28", "z_28", "log_ratio_wday", "price_change"]
EXCLUSIONS_FILE = "anomalies.parquet"


def item_day_features(ds: Dataset, days: np.ndarray) -> dict[str, np.ndarray]:
    """Features ``[N, len(days)]`` for the item-days of ``days`` (each needs days d-28..d).

    Also returns ``sales``, ``expected`` (trailing 28-day mean), ``eligible``
    (first sale at least 28 days before d and on sale on d).
    """
    days = np.atleast_1d(np.asarray(days, dtype=np.int64))
    if days.min() <= TRAIL or days.max() > ds.last_day:
        raise ValueError(f"days must be in {TRAIL + 1}..{ds.last_day}")
    lo = int(days.min()) - TRAIL - 1                 # first 0-based column needed
    hi = int(days.max())                             # exclusive end
    S = np.nan_to_num(ds.sales[:, lo:hi].astype(np.float64), nan=0.0)
    j = days - 1 - lo                                # local column of day d
    n = S.shape[0]
    C = np.zeros((n, S.shape[1] + 1))
    np.cumsum(S, axis=1, out=C[:, 1:])
    C2 = np.zeros_like(C)
    np.cumsum(S * S, axis=1, out=C2[:, 1:])
    m28 = (C[:, j] - C[:, j - TRAIL]) / TRAIL        # days d-28 .. d-1
    sd28 = np.sqrt(np.maximum((C2[:, j] - C2[:, j - TRAIL]) / TRAIL - m28 ** 2, 0.0))
    s = S[:, j]
    wd = np.mean(np.stack([S[:, j - 7 * k] for k in range(1, 5)]), axis=0)
    P = ds.prices
    p_now = P[:, days - 1].astype(np.float64)
    p_prev = P[:, days - 8].astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        pc = np.nan_to_num(p_now / p_prev - 1.0, nan=0.0, posinf=0.0, neginf=0.0)
    fs = first_sale_day(ds.sales[:, :hi])
    eligible = (fs[:, None] <= days[None, :] - TRAIL) & ~np.isnan(p_now)
    return {
        "log_sales": np.log1p(s), "log_ratio_28": np.log((s + 1) / (m28 + 1)),
        "z_28": (s - m28) / (sd28 + 1.0), "log_ratio_wday": np.log((s + 1) / (wd + 1)),
        "price_change": pc, "sales": s, "expected": m28, "eligible": eligible,
    }


def _store_totals(ds: Dataset, days: np.ndarray) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Store totals on ``days`` and their same-weekday mean over the previous four weeks.

    Returns ``(store names, totals [S, D], expected [S, D], r [S, D])`` with
    ``r = log((total + 1) / (expected + 1))``. Only the needed columns are read.
    """
    days = np.atleast_1d(np.asarray(days, dtype=np.int64))
    lo, hi = int(days.min()) - TRAIL - 1, int(days.max())
    stores = ds.meta["store_id"].astype(str).to_numpy()
    names = sorted(set(stores))
    S = np.nan_to_num(ds.sales[:, lo:hi].astype(np.float64), nan=0.0)
    tot = np.stack([S[stores == s].sum(axis=0) for s in names])
    j = days - 1 - lo
    exp = np.mean(np.stack([tot[:, j - 7 * k] for k in range(1, 5)]), axis=0)
    cur = tot[:, j]
    return names, cur, exp, np.log((cur + 1) / (exp + 1))


@dataclass
class AnomalyDetector:
    contamination: float = 0.002
    history_days: int = 90
    seed: int = 42
    n_estimators: int = 200
    min_abs_dev: float = 3.0
    min_ratio: float = 2.0
    store_threshold: float = 5.0
    max_fit_rows: int = 300_000
    forest: IsolationForest | None = None
    threshold: float | None = None           # on ``score``; > threshold = Isolation Forest outlier
    end_day: int | None = None
    store_stats: dict = field(default_factory=dict)   # store -> {"median", "scale"}
    n_fit_rows: int = 0

    @classmethod
    def from_config(cls, cfg) -> "AnomalyDetector":
        a = ml_cfg(cfg, "anomaly")
        return cls(contamination=float(a.get("contamination", 0.002)),
                   history_days=int(a.get("history_days", 90)), seed=int(cfg["model"]["seed"]),
                   n_estimators=int(a.get("n_estimators", 200)),
                   min_abs_dev=float(a.get("min_abs_dev", 3.0)),
                   min_ratio=float(a.get("min_ratio", 2.0)),
                   store_threshold=float(a.get("store_threshold", 5.0)))

    def fit(self, ds: Dataset, end_day: int | None = None) -> "AnomalyDetector":
        """Fit on item-days ``end_day-history_days+1 .. end_day`` (data after end_day is ignored)."""
        end_day = int(end_day or ds.last_day)
        if end_day > ds.last_day:
            raise ValueError(f"end_day d_{end_day} after data end d_{ds.last_day}")
        start = max(end_day - self.history_days + 1, TRAIL + 1)
        if start > end_day:
            raise ValueError(f"need more than {TRAIL} days of data to fit the anomaly detector")
        hist = ds.truncate(end_day)
        days = np.arange(start, end_day + 1)
        f = item_day_features(hist, days)
        X = np.stack([f[k][f["eligible"]] for k in ITEM_FEATURES], axis=1)
        if len(X) < 10:
            raise ValueError("too few eligible item-days to fit the anomaly detector")
        rng = np.random.default_rng(self.seed)
        if len(X) > self.max_fit_rows:
            X = X[np.sort(rng.choice(len(X), self.max_fit_rows, replace=False))]
        self.forest = IsolationForest(n_estimators=self.n_estimators,
                                      contamination=self.contamination,
                                      random_state=self.seed, n_jobs=1).fit(X)
        self.threshold = float(-self.forest.offset_)
        self.n_fit_rows = int(len(X))
        # store-day robust stats
        sdays = np.arange(max(end_day - self.history_days + 1, TRAIL + 1), end_day + 1)
        names, _, _, r = _store_totals(hist, sdays)
        self.store_stats = {}
        for k, s in enumerate(names):
            med = float(np.median(r[k]))
            mad = float(np.median(np.abs(r[k] - med)))
            self.store_stats[s] = {"median": med, "scale": max(1.4826 * mad, 0.02)}
        self.end_day = end_day
        return self

    def _check(self, ds: Dataset, d: int) -> None:
        if self.forest is None:
            raise RuntimeError("AnomalyDetector is not fitted")
        if d <= self.end_day:
            raise ValueError(f"day d_{d} is not after the detector's fit window (ends d_{self.end_day})")
        if d > ds.last_day:
            raise ValueError(f"day d_{d} not in data (ends d_{ds.last_day})")

    def score_day(self, ds: Dataset, d: int) -> pd.DataFrame:
        """Score every series on day ``d`` (``ds`` must include day d; d > fit end_day)."""
        d = int(d)
        self._check(ds, d)
        f = item_day_features(ds, np.array([d]))
        X = np.stack([f[k][:, 0] for k in ITEM_FEATURES], axis=1)
        score = -self.forest.score_samples(X)
        s, e = f["sales"][:, 0], f["expected"][:, 0]
        ratio = (s + 1) / (e + 1)
        effect = (np.abs(s - e) >= self.min_abs_dev) & \
                 ((ratio >= self.min_ratio) | (ratio <= 1.0 / self.min_ratio))
        flag = (score > self.threshold) & f["eligible"][:, 0] & effect
        m = ds.meta
        return pd.DataFrame({"row": np.arange(ds.n_series), "d": d,
                             "id": m["id"].astype(str).to_numpy(),
                             "store_id": m["store_id"].astype(str).to_numpy(),
                             "item_id": m["item_id"].astype(str).to_numpy(),
                             "score": score, "is_anomaly": flag, "sales": s, "expected": e})

    def score_store_days(self, ds: Dataset, d: int) -> pd.DataFrame:
        """Robust z-score of each store's total sales on day ``d``."""
        d = int(d)
        self._check(ds, d)
        names, tot, exp, r = _store_totals(ds, np.array([d]))
        has_event = bool(pd.notna(ds.calendar["event_name_1"].iloc[d - 1])) \
            if "event_name_1" in ds.calendar else False
        thr = self.store_threshold * (2.0 if has_event else 1.0)
        rows = []
        for k, s in enumerate(names):
            st = self.store_stats.get(s, {"median": 0.0, "scale": 0.1})
            z = abs(float(r[k, 0]) - st["median"]) / st["scale"]
            rows.append({"store_id": s, "d": d, "score": z, "is_anomaly": bool(z > thr),
                         "sales": float(tot[k, 0]), "expected": float(exp[k, 0])})
        return pd.DataFrame(rows, columns=["store_id", "d", "score", "is_anomaly", "sales", "expected"])

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.__dict__, path)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "AnomalyDetector":
        obj = cls()
        obj.__dict__.update(joblib.load(Path(path)))
        return obj


# -- training exclusions ----------------------------------------------------------------------

def exclusions_from_flags(ds: Dataset, items: pd.DataFrame | None,
                          stores: pd.DataFrame | None = None) -> pd.DataFrame:
    """``id, d, kind, score`` for flagged item-days plus every item-day of a flagged store-day."""
    parts = []
    if items is not None and len(items):
        it = items[items["is_anomaly"]] if "is_anomaly" in items else items
        parts.append(pd.DataFrame({"id": it["id"].astype(str).to_numpy(),
                                   "d": it["d"].astype(int).to_numpy(), "kind": "item",
                                   "score": it["score"].astype(float).to_numpy()}))
    if stores is not None and len(stores):
        st = stores[stores["is_anomaly"]] if "is_anomaly" in stores else stores
        ids = ds.meta["id"].astype(str).to_numpy()
        sid = ds.meta["store_id"].astype(str).to_numpy()
        for _, r in st.iterrows():
            sel = ids[sid == r["store_id"]]
            parts.append(pd.DataFrame({"id": sel, "d": int(r["d"]), "kind": "store_day",
                                       "score": float(r["score"])}))
    if not parts:
        return pd.DataFrame({"id": pd.Series(dtype=str), "d": pd.Series(dtype="int64"),
                             "kind": pd.Series(dtype=str), "score": pd.Series(dtype=float)})
    return pd.concat(parts, ignore_index=True).drop_duplicates(["id", "d"], keep="first")


def _exclusions_path(cfg) -> Path:
    return cfg.paths.processed / EXCLUSIONS_FILE


def load_exclusions(cfg) -> pd.DataFrame:
    """Item-days excluded from training: columns ``id, d`` (+ ``kind, score``)."""
    p = _exclusions_path(cfg)
    if not p.exists():
        return pd.DataFrame({"id": pd.Series(dtype=str), "d": pd.Series(dtype="int64"),
                             "kind": pd.Series(dtype=str), "score": pd.Series(dtype=float)})
    df = pd.read_parquet(p)
    df["id"] = df["id"].astype(str)
    df["d"] = df["d"].astype("int64")
    return df


def record_exclusions(cfg, flags: pd.DataFrame) -> None:
    """Append flagged item-days (columns ``id, d``; rows with ``is_anomaly == False`` are
    ignored) to ``processed/anomalies.parquet``; duplicates keep the newest record."""
    if flags is None or not len(flags):
        return
    if not {"id", "d"} <= set(flags.columns):
        raise ValueError("flags need columns id and d")
    f = flags[flags["is_anomaly"].astype(bool)] if "is_anomaly" in flags else flags
    if not len(f):
        return
    new = pd.DataFrame({"id": f["id"].astype(str).to_numpy(), "d": f["d"].astype("int64").to_numpy(),
                        "kind": (f["kind"].astype(str).to_numpy() if "kind" in f else "item"),
                        "score": (f["score"].astype(float).to_numpy() if "score" in f else np.nan)})
    old = load_exclusions(cfg)
    out = pd.concat([old, new], ignore_index=True) if len(old) else new
    out = out.drop_duplicates(["id", "d"], keep="last").sort_values(["d", "id"]).reset_index(drop=True)
    p = _exclusions_path(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(p)
