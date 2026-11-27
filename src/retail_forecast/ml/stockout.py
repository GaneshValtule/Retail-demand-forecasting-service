"""Stockout-risk classifier: will a product's stock hit zero within the next 7 days?

Training data (the *panel*)
---------------------------
:func:`build_panel` replays the decision layer (``decision.Inventory`` + the
q90 order-up-to rule, reviews every ``review_days`` from ``start_day``) with a
forecast model whose cut-off is ``<= start_day``, exactly like
``decision.simulate``. For every series and panel day ``t`` it records the
state at the end of day ``t`` (after that day's sales and any order placed
that day) and the label

    label = 1 if on some day in t+1 .. t+horizon_days demand is not fully met
            or the day's sales empty the shelf (on hand reaches 0 after a sale).

Panel days run from ``start_day`` to ``end_day - horizon_days`` so every label
is known by ``end_day``; nothing after ``end_day`` is read.

Forecast reuse: forecasts are made from origins ``t0 = start_day, start_day + B,
...`` with ``B = min_lag - max(horizon_days, L + R) + 1`` and horizon
``min_lag``; panel/review day ``t`` in ``[t0, t0 + B)`` reads days ``t+1 ..`` from
the forecast of origin ``t0 <= t``. A forecast never uses data newer than the
day it is used on, and with the current feature set (every sales feature of a
target day ``d`` ends at ``d - min_lag``) the values equal a fresh forecast from
``t`` (checked in the tests). This cuts ~365 forecast calls to ~20.

Features (:data:`FEATURES`), all known at the end of day ``t``
---------------------------------------------------------------
forecast range over the next 7 days (``q10_7, q50_7, q90_7``, spread), q90 over
the lead time, stock (``on_hand, on_order, arriving_7``), days of cover, stock
minus q50/q90 demand, recent sales (mean 7/28 days, trend, zero share), price
change over the last week and the coming week, events and SNAP days in the next
7 days, days to the next review, product segment and the reorder rule's
``stockout_flag``.

Models: LightGBM binary (``scale_pos_weight = negatives / positives``) vs
``LogisticRegression(class_weight="balanced")`` on standardised
signed-log1p features (median-imputed). Thresholds maximise F1 on the last
``threshold_days`` days of the training data, with models fitted on the days
before them (purged by ``horizon_days``), then both models are refitted on all
training rows.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ..data.dataset import Dataset
from ..decision.inventory import Inventory
from ..decision.reorder import reorder_quantity, stockout_flag
from ..models.lgbm import ForecastModel
from ..models.tracking import git_commit, start_run
from ._common import ml_cfg, write_json
from .segmentation import Segmenter, window_stats

log = logging.getLogger(__name__)

FEATURES = [
    "q10_7", "q50_7", "q90_7", "spread_7", "q90_lead",
    "on_hand", "on_order", "arriving_7", "days_cover", "gap_q50_7", "gap_q90_7",
    "mean_7", "mean_28", "trend_7_28", "zero_share_28",
    "price_change", "price_change_next_7", "event_next_7", "snap_next_7",
    "days_to_review", "segment", "rule_flag",
]
ID_COLS = ["d", "row", "store_id"]
COVER_CAP = 99.0

# Shallow, strongly regularised trees: positives are rare (~0.3% of item-days on synthetic data) and
# with scale_pos_weight = neg/pos deeper trees overfit them (PR-AUC 0.06 with 63 leaves vs 0.21 here,
# 600-series check, see the ml section of docs/CONTRACTS.md).
DEFAULT_LGB = {"objective": "binary", "learning_rate": 0.05, "num_leaves": 7,
               "min_data_in_leaf": 200, "feature_fraction": 0.9, "bagging_fraction": 0.8,
               "bagging_freq": 1, "lambda_l2": 10.0, "verbose": -1}
DEFAULT_ROUNDS = 200


# -- feature context --------------------------------------------------------------------------

class _Context:
    """Precomputed sales cumsums (columns ``lo .. hi-1``), prices and calendar counts."""

    def __init__(self, ds: Dataset, lo: int, hi: int, horizon: int):
        if lo < 0 or hi > ds.last_day:
            raise ValueError("feature context outside the data")
        S = np.nan_to_num(ds.sales[:, lo:hi].astype(np.float64), nan=0.0)
        n = S.shape[0]
        self.lo, self.hi, self.H = lo, hi, horizon
        self.S = S
        self.C = np.zeros((n, S.shape[1] + 1))
        np.cumsum(S, axis=1, out=self.C[:, 1:])
        self.Z = np.zeros_like(self.C)
        np.cumsum(S == 0, axis=1, out=self.Z[:, 1:])
        self.P = ds.prices
        cal = ds.calendar
        ev = cal["event_name_1"].notna().to_numpy(dtype=np.float64) if "event_name_1" in cal \
            else np.zeros(len(cal))
        self.ev_cum = np.concatenate([[0.0], np.cumsum(ev)])          # ev_cum[d] = events in days 1..d
        states = ds.meta["state_id"].astype(str).to_numpy()
        self.state_names = sorted(set(states))
        self.state_idx = np.searchsorted(self.state_names, states)
        snap = np.zeros((len(self.state_names), len(cal)))
        for k, st in enumerate(self.state_names):
            if f"snap_{st}" in cal:
                snap[k] = cal[f"snap_{st}"].to_numpy(dtype=np.float64)
        self.snap_cum = np.concatenate([np.zeros((len(self.state_names), 1)),
                                        np.cumsum(snap, axis=1)], axis=1)
        self.n_cal = len(cal)

    def window_sum(self, M: np.ndarray, t: int, w: int) -> np.ndarray:
        """Sum over days t-w+1..t of the cumsum matrix ``M`` (NaN if it starts before ``lo``)."""
        e = t - self.lo
        s = e - w
        if s < 0:
            return np.full(M.shape[0], np.nan)
        return M[:, e] - M[:, s]

    def price(self, d: int) -> np.ndarray:
        if d < 1 or d > self.P.shape[1]:
            return np.full(self.P.shape[0], np.nan)
        return self.P[:, d - 1].astype(np.float64)

    def cal_count(self, cum: np.ndarray, t: int) -> np.ndarray:
        a, b = min(t, self.n_cal), min(t + self.H, self.n_cal)
        return cum[..., b] - cum[..., a]


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        r = a / b - 1.0
    return np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)


def _feature_block(ctx: _Context, t: int, q10: np.ndarray, q50: np.ndarray, q90: np.ndarray,
                   on_hand: np.ndarray, on_order: np.ndarray, arriving: np.ndarray,
                   segment: np.ndarray, lead_time: int, days_to_review: float) -> dict:
    """Feature columns ``[N]`` at the end of day ``t``; q-matrices start at day ``t+1``."""
    H, L = ctx.H, int(lead_time)
    q10_7, q50_7, q90_7 = q10[:, :H].sum(1), q50[:, :H].sum(1), q90[:, :H].sum(1)
    q90_lead = q90[:, :L].sum(1)
    daily = q50_7 / H
    with np.errstate(invalid="ignore", divide="ignore"):
        cover = np.where(daily > 1e-9, on_hand / np.where(daily > 1e-9, daily, 1.0), COVER_CAP)
    mean_7 = ctx.window_sum(ctx.C, t, 7) / 7
    mean_28 = ctx.window_sum(ctx.C, t, 28) / 28
    with np.errstate(invalid="ignore", divide="ignore"):
        trend = (mean_7 + 0.1) / (mean_28 + 0.1)
    p_t = ctx.price(t)
    n = len(on_hand)
    return {
        "q10_7": q10_7, "q50_7": q50_7, "q90_7": q90_7, "spread_7": q90_7 - q10_7,
        "q90_lead": q90_lead, "on_hand": on_hand, "on_order": on_order, "arriving_7": arriving,
        "days_cover": np.clip(cover, 0, COVER_CAP),
        "gap_q50_7": on_hand + arriving - q50_7, "gap_q90_7": on_hand + arriving - q90_7,
        "mean_7": mean_7, "mean_28": mean_28, "trend_7_28": trend,
        "zero_share_28": ctx.window_sum(ctx.Z, t, 28) / 28,
        "price_change": _ratio(p_t, ctx.price(t - 7)),
        "price_change_next_7": _ratio(ctx.price(t + H), p_t),
        "event_next_7": np.full(n, ctx.cal_count(ctx.ev_cum, t)),
        "snap_next_7": ctx.cal_count(ctx.snap_cum, t)[ctx.state_idx],
        "days_to_review": np.full(n, float(days_to_review)),
        "segment": np.asarray(segment, dtype=np.float64),
        "rule_flag": stockout_flag(q90, on_hand, L).astype(np.float64),
    }


def _arriving(inv: Inventory, t: int, horizon: int) -> np.ndarray:
    out = np.zeros(inv.n_series)
    for arrival, q in inv.pending:
        if arrival <= t + horizon:
            out += q
    return out


def _days_to_review(t: int, anchor: int | None, review: int) -> float:
    if anchor is None:
        return float("nan")
    return float(review - ((t - anchor) % review))


def _settings(cfg) -> dict:
    s = ml_cfg(cfg, "stockout")
    d = cfg["decision"]
    return {"H": int(s.get("horizon_days", 7)), "L": int(d["lead_time_days"]),
            "R": int(d["review_days"]), "cover": float(d["initial_days_of_cover"]),
            "panel_days": int(s.get("panel_days", 364)), "stride": int(s.get("panel_stride", 1)),
            "top_k": int(s.get("top_k", 50))}


# -- panel ----------------------------------------------------------------------------------

def build_panel(cfg, ds_full: Dataset, start_day: int, end_day: int, model: ForecastModel,
                segmenter: Segmenter | None = None, stride: int = 1) -> pd.DataFrame:
    """Replay inventory + reorder rule over ``start_day .. end_day``; one row per series and panel
    day ``t`` in ``start_day .. end_day - horizon_days`` (every ``stride``-th day).

    Columns: ``d`` (= t), ``row``, ``store_id``, :data:`FEATURES`, ``label``, ``rule_score``
    (q90 over the lead time minus on hand). ``panel.attrs["timings"]`` holds timings.
    """
    t_all = time.time()
    st = _settings(cfg)
    H, L, R = st["H"], st["L"], st["R"]
    start_day, end_day, stride = int(start_day), int(end_day), max(1, int(stride))
    if model.cutoff_day is None or model.cutoff_day > start_day:
        raise ValueError(f"forecast model cut-off d_{model.cutoff_day} is after the panel start "
                         f"d_{start_day}: its forecasts would be in-sample")
    if end_day > ds_full.last_day:
        raise ValueError(f"end_day d_{end_day} after data end d_{ds_full.last_day}")
    last_t = end_day - H
    if last_t < start_day:
        raise ValueError("panel too short: need end_day - start_day >= horizon_days")
    if start_day < 29:
        raise ValueError("panel start needs at least 28 days of history")
    min_lag = model.spec.min_lag
    need = max(H, L + R)
    block = min_lag - need + 1
    if block < 1:
        raise ValueError(f"max(horizon_days, L+R) = {need} exceeds the model's min_lag {min_lag}")
    n = ds_full.n_series
    ds = ds_full.truncate(end_day)                       # nothing after end_day is visible
    S = ds.sales

    # forecasts, reused within blocks of `block` days
    t0 = time.time()
    chunks: dict[int, dict[str, np.ndarray]] = {}
    for origin in range(start_day, end_day, block):
        h = min(min_lag, ds.n_calendar_days - origin)
        fc = model.forecast(ds, origin=origin, horizon=h)
        chunks[origin] = {c: np.nan_to_num(ForecastModel.to_matrix(fc, c, n), nan=0.0)
                          for c in ("q10", "q50", "q90")}
    fc_secs = time.time() - t0

    def q_at(t: int) -> dict[str, np.ndarray]:
        origin = start_day + ((t - start_day) // block) * block
        off = t - origin
        return {c: m[:, off:off + need] for c, m in chunks[origin].items()}

    # segments for every panel day (window ending at t), one vectorised pass
    panel_days = np.arange(start_day, last_t + 1, stride)
    if segmenter is not None and segmenter.fitted:
        w = segmenter.fit_window or segmenter.window
        ws = window_stats(S, panel_days, w)
        seg = segmenter.assign(ws["mean"], ws["zero_share"], ws["cv"])      # [N, D]
    else:
        seg = np.full((n, len(panel_days)), np.nan)

    t1 = time.time()
    ctx = _Context(ds, max(0, start_day - 28), end_day, H)
    inv = Inventory.initial(S[:, :start_day], st["cover"])
    span = end_day - start_day
    event = np.zeros((n, span + 1), dtype=bool)          # column k = day start_day + k
    blocks = []
    k_panel = 0
    for t in range(start_day, end_day + 1):
        if t > start_day:
            inv.receive(t)
            s = inv.consume(S[:, t - 1])
            event[:, t - start_day] = s.stockout | ((s.met > 0) & (s.on_hand_end <= 0))
        is_review = (t - start_day) % R == 0
        q = q_at(t) if t < end_day else None
        if is_review and t < end_day:
            qty = reorder_quantity(q["q90"], inv.on_hand, inv.on_order, L, R)
            inv.place(t, qty, L)
        if k_panel < len(panel_days) and t == panel_days[k_panel]:
            f = _feature_block(ctx, t, q["q10"], q["q50"], q["q90"], inv.on_hand.copy(),
                               inv.on_order, _arriving(inv, t, H), seg[:, k_panel], L,
                               _days_to_review(t, start_day, R))
            f["d"] = np.full(n, t, dtype=np.int32)
            f["row"] = np.arange(n, dtype=np.int32)
            blocks.append(f)
            k_panel += 1
    # label of day t = any event on t+1..t+H
    ev_cum = np.concatenate([np.zeros((n, 1), dtype=np.int32), np.cumsum(event, axis=1, dtype=np.int32)],
                            axis=1)
    cols = {c: np.concatenate([b[c] for b in blocks]) for c in ["d", "row"] + FEATURES}
    d = cols["d"].astype(np.int64)
    r = cols["row"].astype(np.int64)
    k = d - start_day
    label = (ev_cum[r, k + H + 1] - ev_cum[r, k + 1]) > 0
    out = pd.DataFrame({"d": cols["d"], "row": cols["row"],
                        "store_id": pd.Categorical(ds.meta["store_id"].astype(str).to_numpy()[r])})
    for c in FEATURES:
        out[c] = cols[c].astype(np.float32)
    out["label"] = label.astype(np.int8)
    out["rule_score"] = (out["q90_lead"] - out["on_hand"]).astype(np.float32)
    out.attrs["timings"] = {"forecast_seconds": round(fc_secs, 2),
                            "replay_seconds": round(time.time() - t1, 2),
                            "total_seconds": round(time.time() - t_all, 2),
                            "n_forecast_origins": len(chunks), "reuse_block_days": block,
                            "n_rows": int(len(out)), "n_series": n, "n_panel_days": len(panel_days),
                            "start_day": start_day, "end_day": end_day, "stride": stride}
    log.info("stockout panel d_%d..d_%d: %d rows, positive rate %.3f, %.1fs (forecasts %.1fs)",
             start_day, last_t, len(out), out["label"].mean(), time.time() - t_all, fc_secs)
    return out


def risk_features(cfg, ds: Dataset, day: int, inventory: Inventory, forecast: pd.DataFrame,
                  segmenter: Segmenter | None, *, review_anchor: int | None = None) -> pd.DataFrame:
    """:data:`FEATURES` for "today" (end of ``day``) for the live pipeline.

    ``inventory`` is the state at the end of ``day`` (after sales and any order placed
    today); ``forecast`` holds ``row, d, q10, q50, q90`` for days ``day+1 ..`` (at least
    ``max(horizon_days, lead_time)`` days); ``review_anchor`` is a review day of the
    schedule (e.g. the pipeline's inventory start day), else ``days_to_review`` is NaN.
    """
    st = _settings(cfg)
    H, L, R = st["H"], st["L"], st["R"]
    day = int(day)
    if ds.last_day < day:
        raise ValueError(f"data ends at d_{ds.last_day}, need d_{day}")
    ds = ds.truncate(day)
    n = ds.n_series
    fc = forecast[forecast["d"] > day]
    days = np.sort(fc["d"].unique())
    if len(days) < max(H, L) or days[0] != day + 1:
        raise ValueError(f"forecast must cover days d_{day + 1}..d_{day + max(H, L)}")
    q = {c: np.nan_to_num(ForecastModel.to_matrix(fc, c, n), nan=0.0) for c in ("q10", "q50", "q90")}
    if segmenter is not None and segmenter.fitted:
        seg = segmenter.codes_at(ds.sales, day)
    else:
        seg = np.full(n, np.nan)
    ctx = _Context(ds, max(0, day - 28), day, H)
    f = _feature_block(ctx, day, q["q10"], q["q50"], q["q90"], np.asarray(inventory.on_hand, float),
                       inventory.on_order, _arriving(inventory, day, H), seg, L,
                       _days_to_review(day, review_anchor, R))
    out = pd.DataFrame({"d": np.full(n, day, dtype=np.int32), "row": np.arange(n, dtype=np.int32),
                        "store_id": ds.meta["store_id"].astype(str).to_numpy()})
    for c in FEATURES:
        out[c] = np.asarray(f[c], dtype=np.float32)
    out["rule_score"] = (out["q90_lead"] - out["on_hand"]).astype(np.float32)
    return out


# -- classifier -------------------------------------------------------------------------------

def _signed_log1p(X):
    X = np.asarray(X, dtype=np.float64)
    return np.sign(X) * np.log1p(np.abs(X))


def _make_logreg(seed: int) -> Pipeline:
    return Pipeline([
        ("log", FunctionTransformer(_signed_log1p)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(class_weight="balanced", solver="newton-cholesky",
                                   max_iter=200, random_state=seed)),
    ])


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Threshold maximising F1 on ``(y, p)`` -> (threshold, f1)."""
    y = np.asarray(y).astype(int)
    if y.sum() == 0 or y.sum() == len(y):
        return 0.5, float("nan")
    prec, rec, thr = precision_recall_curve(y, p)
    with np.errstate(invalid="ignore", divide="ignore"):
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)[:-1]
    i = int(np.nanargmax(f1))
    return float(thr[i]), float(f1[i])


@dataclass
class StockoutClassifier:
    features: list[str] = field(default_factory=lambda: list(FEATURES))
    params: dict = field(default_factory=lambda: dict(DEFAULT_LGB))
    num_boost_round: int = DEFAULT_ROUNDS
    seed: int = 42
    horizon: int = 7
    threshold_days: int = 28
    num_threads: int = 0
    pos_weight: str = "balanced"         # scale_pos_weight = neg/pos ("balanced") or sqrt(neg/pos)
    booster: lgb.Booster | None = None
    baseline: Pipeline | None = None
    threshold: float = 0.5               # lgbm
    baseline_threshold: float = 0.5      # logreg
    info: dict = field(default_factory=dict)
    segmenter: Segmenter | None = None   # the segmenter whose codes the "segment" feature holds

    @classmethod
    def from_config(cls, cfg) -> "StockoutClassifier":
        s = ml_cfg(cfg, "stockout")
        return cls(params={**DEFAULT_LGB, **(s.get("params") or {})},
                   num_boost_round=int(s.get("num_boost_round", DEFAULT_ROUNDS)), seed=int(cfg["model"]["seed"]),
                   horizon=int(s.get("horizon_days", 7)),
                   threshold_days=int(s.get("threshold_days", 28)),
                   pos_weight=str(s.get("pos_weight", "balanced")),
                   num_threads=int(cfg["model"]["params"].get("num_threads", 0) or 0))

    # -- fitting ---------------------------------------------------------
    def _fit_models(self, df: pd.DataFrame) -> tuple[lgb.Booster, Pipeline, dict]:
        X = df[self.features].to_numpy(dtype=np.float32)
        y = df["label"].to_numpy().astype(int)
        pos = int(y.sum())
        if pos == 0 or pos == len(y):
            raise ValueError("training rows need both classes")
        spw = (len(y) - pos) / pos
        if self.pos_weight == "sqrt":
            spw = float(np.sqrt(spw))
        params = {**self.params, "scale_pos_weight": spw, "seed": self.seed, "deterministic": True,
                  "force_row_wise": True, "num_threads": self.num_threads}
        booster = lgb.train(params, lgb.Dataset(X, y, feature_name=self.features, params={"verbose": -1}),
                            num_boost_round=self.num_boost_round)
        logreg = _make_logreg(self.seed).fit(X, y)
        return booster, logreg, {"n_rows": int(len(y)), "positives": pos, "scale_pos_weight": spw}

    def fit(self, panel: pd.DataFrame) -> "StockoutClassifier":
        t0 = time.time()
        days = np.sort(panel["d"].unique())
        val_start = int(days.max()) - self.threshold_days + 1
        inner = panel["d"].to_numpy() + self.horizon < val_start   # labels end before val_start
        val = panel["d"].to_numpy() >= val_start
        how = "in-sample"
        try:
            if inner.sum() and val.sum() and len(days) > 2 * self.threshold_days:
                b, lr, _ = self._fit_models(panel[inner])
                pv = panel[val]
                Xv = pv[self.features].to_numpy(dtype=np.float32)
                yv = pv["label"].to_numpy()
                if 0 < yv.sum() < len(yv):
                    self.threshold, f1 = best_f1_threshold(yv, b.predict(Xv, num_threads=self.num_threads))
                    self.baseline_threshold, f1b = best_f1_threshold(yv, lr.predict_proba(Xv)[:, 1])
                    how = f"last {self.threshold_days} training days (models fitted on earlier days)"
        except ValueError:
            pass
        self.booster, self.baseline, info = self._fit_models(panel)
        if how == "in-sample":
            X = panel[self.features].to_numpy(dtype=np.float32)
            y = panel["label"].to_numpy()
            self.threshold, _ = best_f1_threshold(y, self.booster.predict(X, num_threads=self.num_threads))
            self.baseline_threshold, _ = best_f1_threshold(y, self.baseline.predict_proba(X)[:, 1])
        self.info = {**info, "threshold_chosen_on": how, "threshold": self.threshold,
                     "baseline_threshold": self.baseline_threshold,
                     "train_days": [int(days.min()), int(days.max())],
                     "fit_seconds": round(time.time() - t0, 2)}
        return self

    # -- prediction ------------------------------------------------------
    def _X(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.features].to_numpy(dtype=np.float32)

    def predict_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """LightGBM P(stockout within horizon) per row."""
        if self.booster is None:
            raise RuntimeError("StockoutClassifier is not fitted")
        return self.booster.predict(self._X(features_df), num_threads=self.num_threads)

    def baseline_proba(self, features_df: pd.DataFrame) -> np.ndarray:
        """Logistic-regression P(stockout) per row."""
        return self.baseline.predict_proba(self._X(features_df))[:, 1]

    # -- persistence -----------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(path / "lgbm.txt"))
        joblib.dump(self.baseline, path / "logreg.joblib")
        meta = {"features": self.features, "params": self.params,
                "num_boost_round": self.num_boost_round, "seed": self.seed, "horizon": self.horizon,
                "threshold_days": self.threshold_days, "num_threads": self.num_threads,
                "pos_weight": self.pos_weight,
                "threshold": self.threshold, "baseline_threshold": self.baseline_threshold,
                "info": self.info,
                "segmenter": self.segmenter.to_dict() if self.segmenter is not None else None}
        write_json(path / "stockout.json", meta)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "StockoutClassifier":
        path = Path(path)
        meta = json.loads((path / "stockout.json").read_text(encoding="utf-8"))
        seg = meta.get("segmenter")
        return cls(features=meta["features"], params=meta["params"],
                   num_boost_round=meta["num_boost_round"], seed=meta["seed"], horizon=meta["horizon"],
                   threshold_days=meta["threshold_days"], num_threads=meta.get("num_threads", 0),
                   pos_weight=meta.get("pos_weight", "balanced"),
                   booster=lgb.Booster(model_file=str(path / "lgbm.txt")),
                   baseline=joblib.load(path / "logreg.joblib"), threshold=meta["threshold"],
                   baseline_threshold=meta["baseline_threshold"], info=meta.get("info") or {},
                   segmenter=Segmenter.from_dict(seg) if seg else None)


# -- evaluation -------------------------------------------------------------------------------

def top_k_recall(df: pd.DataFrame, score: np.ndarray, k: int) -> tuple[float | None, float | None]:
    """Mean over (store, day) groups with >= 1 positive of recall among the ``k`` highest scores;
    also the mean precision of those top ``k``. Ties are broken by row order."""
    g = pd.DataFrame({"store": df["store_id"].astype(str).to_numpy(), "d": df["d"].to_numpy(),
                      "s": -np.asarray(score, dtype=np.float64), "y": df["label"].to_numpy()})
    g = g.sort_values(["store", "d", "s"], kind="mergesort")
    g["top"] = g.groupby(["store", "d"], sort=False).cumcount() < k
    agg = g.assign(hit=g["y"] * g["top"]).groupby(["store", "d"], sort=False).agg(
        pos=("y", "sum"), hit=("hit", "sum"), n_top=("top", "sum"))
    has = agg["pos"] > 0
    rec = float((agg.loc[has, "hit"] / agg.loc[has, "pos"]).mean()) if has.any() else None
    prec = float((agg["hit"] / agg["n_top"].clip(lower=1)).mean()) if len(agg) else None
    return rec, prec


def _binary_metrics(df: pd.DataFrame, score: np.ndarray, flag: np.ndarray, k: int) -> dict:
    y = df["label"].to_numpy().astype(int)
    flag = np.asarray(flag, dtype=bool)
    tp = int((flag & (y == 1)).sum())
    rec_k, prec_k = top_k_recall(df, score, k)
    has_both = 0 < y.sum() < len(y)
    return {"precision": tp / flag.sum() if flag.sum() else 0.0,
            "recall": tp / y.sum() if y.sum() else None,
            "f1": (2 * tp / (flag.sum() + y.sum())) if (flag.sum() + y.sum()) else None,
            "pr_auc": float(average_precision_score(y, score)) if has_both else None,
            f"recall_top{k}": rec_k, f"precision_top{k}": prec_k,
            "flagged_share": float(flag.mean())}


def evaluate(cfg, panel: pd.DataFrame, folds: int = 3, *, test_days: int | None = None,
             write: bool = True) -> dict:
    """Time-based folds on ``d``: fold k tests the k-th last block of ``test_days`` (default
    backtest horizon, 28) and trains on rows whose label window ends before the block
    (``d + horizon_days < test_start``). Metrics for lgbm, logreg and the reorder-rule flag.
    Writes ``reports/stockout.json`` when ``write``."""
    st = _settings(cfg)
    k = st["top_k"]
    H = st["H"]
    test_days = int(test_days or cfg["backtest"].get("horizon", 28))
    last = int(panel["d"].max())
    d = panel["d"].to_numpy()
    fold_out = []
    for i, kk in enumerate(range(int(folds), 0, -1), start=1):
        test_start = last - kk * test_days + 1
        test_end = test_start + test_days - 1
        tr = d + H < test_start
        te = (d >= test_start) & (d <= test_end)
        if not tr.any() or not te.any():
            raise ValueError(f"fold {i}: no training or test rows (panel too short for {folds} folds)")
        t0 = time.time()
        clf = StockoutClassifier.from_config(cfg).fit(panel[tr])
        test = panel[te]
        p_lgb = clf.predict_proba(test)
        p_lr = clf.baseline_proba(test)
        res = {
            "lgbm": _binary_metrics(test, p_lgb, p_lgb >= clf.threshold, k),
            "logreg": _binary_metrics(test, p_lr, p_lr >= clf.baseline_threshold, k),
            "rule": _binary_metrics(test, test["rule_score"].to_numpy(),
                                    test["rule_flag"].to_numpy() > 0.5, k),
        }
        res["lgbm"]["threshold"] = clf.threshold
        res["logreg"]["threshold"] = clf.baseline_threshold
        fold_out.append({
            "fold": i, "test_days": [test_start, test_end],
            "train_days": [int(d[tr].min()), int(d[tr].max())],
            "train_label_max_day": int(d[tr].max()) + H,
            "n_train": int(tr.sum()), "n_test": int(te.sum()),
            "train_positive_rate": float(panel["label"].to_numpy()[tr].mean()),
            "test_positive_rate": float(test["label"].mean()),
            "threshold_chosen_on": clf.info.get("threshold_chosen_on"),
            "seconds": round(time.time() - t0, 2), "metrics": res,
        })
        log.info("stockout fold %d d_%d..d_%d: PR-AUC lgbm %.3f logreg %.3f rule %.3f", i,
                 test_start, test_end, res["lgbm"]["pr_auc"] or np.nan,
                 res["logreg"]["pr_auc"] or np.nan, res["rule"]["pr_auc"] or np.nan)

    def mean(model, key):
        v = [f["metrics"][model].get(key) for f in fold_out]
        v = [x for x in v if x is not None and np.isfinite(x)]
        return float(np.mean(v)) if v else None

    keys = ["precision", "recall", "f1", "pr_auc", f"recall_top{k}", f"precision_top{k}", "flagged_share"]
    summary = {m: {key: mean(m, key) for key in keys} for m in ("lgbm", "logreg", "rule")}
    result = {
        "folds": fold_out, "mean": summary,
        "lgbm_beats_logreg_pr_auc": bool((summary["lgbm"]["pr_auc"] or 0) > (summary["logreg"]["pr_auc"] or 0)),
        "positive_rate": float(panel["label"].mean()),
        "settings": {"horizon_days": H, "top_k": k, "folds": int(folds), "test_days": test_days,
                     "lead_time_days": st["L"], "review_days": st["R"],
                     "threshold": "max F1 on the last threshold_days of each training fold "
                                  "(models refitted on all training rows afterwards)",
                     "label": "1 if on some day in t+1..t+horizon demand is not fully met or the "
                              "day's sales empty the shelf (inventory replay with the q90 rule)",
                     "rule": "flag = on_hand < q90 over the lead time (decision.stockout_flag); "
                             "PR-AUC/top-k rank by q90_lead - on_hand"},
        "n_rows": int(len(panel)), "n_series": int(panel["row"].nunique()),
        "panel_days": [int(panel["d"].min()), last],
    }
    if write:
        write_json(cfg.paths.reports / "stockout.json", result)
    return result


def train_and_evaluate(cfg, ds_full: Dataset, end_day: int | None = None,
                       model: ForecastModel | None = None, segmenter: Segmenter | None = None,
                       *, panel_days: int | None = None, stride: int | None = None,
                       folds: int | None = None, save: bool = True
                       ) -> tuple[StockoutClassifier, dict]:
    """Build the panel over ``end_day - panel_days .. end_day``, evaluate on time-based folds,
    fit the final classifier on the whole panel, save it to ``artifacts/stockout`` and write
    ``reports/stockout.json``. Without ``model`` a ForecastModel is fitted at the panel start;
    without ``segmenter`` one is fitted on data up to the panel start."""
    t0 = time.time()
    st = _settings(cfg)
    end_day = int(end_day or ds_full.last_day)
    panel_days = int(panel_days or st["panel_days"])
    stride = int(stride or st["stride"])
    start_day = end_day - panel_days
    timings = {}
    if model is None:
        t = time.time()
        model = ForecastModel.from_config(cfg).fit(ds_full.truncate(start_day))
        timings["forecast_model_fit_seconds"] = round(time.time() - t, 2)
    if segmenter is None:
        segmenter = Segmenter.from_config(cfg).fit(ds_full.truncate(start_day).sales)
    panel = build_panel(cfg, ds_full, start_day, end_day, model, segmenter, stride)
    timings["panel"] = panel.attrs.get("timings")
    clf, result = fit_classifier(cfg, panel, segmenter, folds=folds, save=save)
    result["timings"] = {**timings, **result["timings"], "total_seconds": round(time.time() - t0, 2)}
    result.update({"end_day": end_day, "start_day": start_day, "stride": stride,
                   "forecast_model_cutoff_day": model.cutoff_day})
    write_json(cfg.paths.reports / "stockout.json", result)
    return clf, result


def fit_classifier(cfg, panel: pd.DataFrame, segmenter: Segmenter | None, *, folds: int | None = None,
                   save: bool = True) -> tuple[StockoutClassifier, dict]:
    """Evaluate on time-based folds, fit the final classifier on the whole ``panel``, save it to
    ``artifacts/stockout`` (with ``segmenter``, whose codes the panel's segment column holds) and
    write ``reports/stockout.json``."""
    t0 = time.time()
    st = _settings(cfg)
    folds = int(folds or cfg["backtest"].get("folds", 3))
    timings = {}
    result = evaluate(cfg, panel, folds, write=False)
    timings["evaluate_seconds"] = round(time.time() - t0, 2)
    t = time.time()
    clf = StockoutClassifier.from_config(cfg).fit(panel)
    clf.segmenter = segmenter
    timings["final_fit_seconds"] = round(time.time() - t, 2)
    timings["total_seconds"] = round(time.time() - t0, 2)
    result.update({"timings": timings, "final_model": clf.info, "git_commit": git_commit()})
    if save:
        result["artifact"] = str(clf.save(cfg.paths.artifacts / "stockout"))
    write_json(cfg.paths.reports / "stockout.json", result)
    k = st["top_k"]
    with start_run(cfg, "stockout") as run:
        run.log_params({"panel_days": [int(panel["d"].min()), int(panel["d"].max())], "folds": folds,
                        "horizon_days": st["H"], "num_boost_round": clf.num_boost_round,
                        "n_rows": len(panel)})
        run.log_metrics({f"{m}_{key}": v for m, mm in result["mean"].items() for key, v in mm.items()})
        run.log_metrics({"positive_rate": result["positive_rate"],
                         "total_seconds": timings["total_seconds"]})
        run.set_tags({"stage": "stockout", "data_cutoff_day": str(int(panel["d"].max()) + st["H"])})
    log.info("stockout classifier: PR-AUC lgbm %.3f vs logreg %.3f (rule %.3f); recall@%d %.3f",
             result["mean"]["lgbm"]["pr_auc"] or np.nan, result["mean"]["logreg"]["pr_auc"] or np.nan,
             result["mean"]["rule"]["pr_auc"] or np.nan, k,
             result["mean"]["lgbm"][f"recall_top{k}"] or np.nan)
    return clf, result


def merge_panels(old: pd.DataFrame | None, new: pd.DataFrame, keep_days: int) -> pd.DataFrame:
    """Append the rows of ``new`` newer than ``old``'s last day; keep the last ``keep_days`` days."""
    if old is None or not len(old):
        out = new
    else:
        out = pd.concat([old, new[new["d"] > old["d"].max()]], ignore_index=True)
    last = int(out["d"].max())
    out = out[out["d"] > last - keep_days].reset_index(drop=True)
    out["store_id"] = out["store_id"].astype(str).astype("category")
    out.attrs = {}
    return out


def risk_summary(result: dict, k: int = 50) -> dict:
    """``{pr_auc, baseline_pr_auc, recall_top50}`` for ``model_versions.risk_*``."""
    m = result.get("mean", {})
    return {"pr_auc": m.get("lgbm", {}).get("pr_auc"),
            "baseline_pr_auc": m.get("logreg", {}).get("pr_auc"),
            "recall_top50": m.get("lgbm", {}).get(f"recall_top{k}")}
