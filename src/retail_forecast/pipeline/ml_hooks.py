"""Spec-v2 ML steps of the live pipeline (anomalies, segments, stockout risk).

* Anomalies: an :class:`~retail_forecast.ml.anomaly.AnomalyDetector` fitted on
  data up to the last (re)training day (``artifacts/anomaly.joblib``) scores
  each newly ingested day before it is used; flagged item-days and store-days
  go to the ``anomalies`` table and, with ``ml.anomaly.exclude_from_training``,
  to ``processed/anomalies.parquet`` which drops them as training targets of
  later fits.
* Segments: the live model's segmenter labels every series daily
  (``items.segment`` and ``recommendations.segment``).
* Stockout risk: the classifier (``artifacts/stockout/``) is trained at
  bootstrap on a panel replayed over ``ml.stockout.panel_days`` with a forecast
  model fitted at the panel start. Each retrain appends a fresh panel chunk
  replayed over ``T-28 .. T`` with the candidate's backtest twin (cut-off
  ``T-28``, so no extra model fit), keeps the last ``panel_days`` days
  (``artifacts/stockout_panel.parquet``) and refits the classifier. Daily runs
  write ``recommendations.stockout_prob``.

Panel stride in the pipeline: ``ml.stockout.pipeline_stride`` (default 3).
Choose a stride that does not divide ``review_days`` evenly into one phase
(e.g. 3 with a 7-day review), otherwise every panel day sits at the same point
of the review cycle and ``days_to_review`` is constant in training.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import bindparam, update

from .. import db
from ..config import Config
from ..data.dataset import Dataset
from ..ml._common import ml_cfg

log = logging.getLogger(__name__)


def anomaly_path(cfg: Config) -> Path:
    return cfg.paths.artifacts / "anomaly.joblib"


def stockout_dir(cfg: Config) -> Path:
    return cfg.paths.artifacts / "stockout"


def panel_path(cfg: Config) -> Path:
    return cfg.paths.artifacts / "stockout_panel.parquet"


def exclude_enabled(cfg: Config) -> bool:
    return bool(ml_cfg(cfg, "anomaly").get("exclude_from_training", False))


def training_exclusions(cfg: Config) -> pd.DataFrame | None:
    """Item-days to drop from training targets, or None when disabled / none recorded."""
    if not exclude_enabled(cfg):
        return None
    from ..ml.anomaly import load_exclusions
    ex = load_exclusions(cfg)
    return ex if len(ex) else None


# -- anomalies ----------------------------------------------------------------------------
def fit_anomaly_detector(cfg: Config, ds: Dataset, end_day: int) -> dict:
    from ..ml.anomaly import AnomalyDetector
    t0 = time.time()
    det = AnomalyDetector.from_config(cfg).fit(ds, end_day)
    det.save(anomaly_path(cfg))
    return {"end_day": end_day, "threshold": det.threshold, "n_fit_rows": det.n_fit_rows,
            "seconds": round(time.time() - t0, 2)}


def score_anomalies(cfg: Config, eng, ds: Dataset, d: int, dates: np.ndarray) -> dict:
    """Score day ``d`` (fit end must be < d), write flagged rows to ``anomalies``."""
    from ..ml.anomaly import AnomalyDetector, exclusions_from_flags, record_exclusions
    t0 = time.time()
    p = anomaly_path(cfg)
    if not p.exists():
        fit_anomaly_detector(cfg, ds, d - 1)
    det = AnomalyDetector.load(p)
    if det.end_day is None or det.end_day >= d:
        return {"status": "skipped", "reason": f"detector fitted to d_{det.end_day}"}
    items = det.score_day(ds, d)
    stores = det.score_store_days(ds, d)
    excl = exclude_enabled(cfg)
    date = dates[d - 1]
    it = items[items["is_anomaly"]]
    st = stores[stores["is_anomaly"]]
    rows = pd.concat([
        pd.DataFrame({"date": date, "store_id": it["store_id"].to_numpy(),
                      "item_id": it["item_id"].to_numpy(), "kind": "item",
                      "score": it["score"].astype(float).to_numpy(),
                      "sales": it["sales"].astype(float).to_numpy(),
                      "expected": it["expected"].astype(float).to_numpy(),
                      "excluded_from_training": excl}),
        pd.DataFrame({"date": date, "store_id": st["store_id"].to_numpy(), "item_id": None,
                      "kind": "store_day", "score": st["score"].astype(float).to_numpy(),
                      "sales": st["sales"].astype(float).to_numpy(),
                      "expected": st["expected"].astype(float).to_numpy(),
                      "excluded_from_training": excl}),
    ], ignore_index=True)
    rows["item_id"] = rows["item_id"].astype(object).where(rows["item_id"].notna(), None)
    db.replace_rows(eng, db.anomalies, rows, where={"date": date})
    if excl and (len(it) or len(st)):
        record_exclusions(cfg, exclusions_from_flags(ds, it, st))
    return {"items": int(len(it)), "store_days": int(len(st)),
            "seconds": round(time.time() - t0, 2)}


# -- segments -----------------------------------------------------------------------------
def segment_names(model, ds: Dataset, d: int) -> np.ndarray | None:
    """Segment name per series from the window ending at ``d`` (None without a segmenter)."""
    seg = getattr(model, "segmenter", None)
    if seg is None:
        return None
    return seg.name_of(seg.codes_at(ds.sales[:, :d]))


def write_item_segments(eng, ds: Dataset, names: np.ndarray) -> None:
    t = db.items
    stmt = (update(t).where(t.c.store_id == bindparam("b_store"), t.c.item_id == bindparam("b_item"))
            .values(segment=bindparam("b_segment")))
    rows = [{"b_store": s, "b_item": i, "b_segment": str(n)} for s, i, n in
            zip(ds.meta["store_id"].astype(str), ds.meta["item_id"].astype(str), names)]
    with eng.begin() as conn:
        for k in range(0, len(rows), 5000):
            conn.execute(stmt, rows[k:k + 5000])


# -- stockout classifier ------------------------------------------------------------------
def _stride(cfg: Config) -> int:
    s = ml_cfg(cfg, "stockout")
    return int(s.get("pipeline_stride", 3))


def load_classifier(cfg: Config):
    from ..ml.stockout import StockoutClassifier
    p = stockout_dir(cfg)
    if not (p / "stockout.json").exists():
        return None
    return StockoutClassifier.load(p)


def risk_metrics(result: dict | None) -> dict:
    if not result:
        return {}
    from ..ml.stockout import risk_summary
    r = risk_summary(result)
    return {"risk_pr_auc": r["pr_auc"], "risk_baseline_pr_auc": r["baseline_pr_auc"],
            "risk_recall_top50": r["recall_top50"]}


def _finish(cfg: Config, panel: pd.DataFrame, segmenter, t0: float, how: str) -> dict:
    from ..ml.stockout import fit_classifier
    panel.to_parquet(panel_path(cfg), index=False)
    try:
        _, res = fit_classifier(cfg, panel, segmenter)
    except ValueError as exc:   # panel too short / one class only: keep the previous classifier
        log.warning("stockout classifier not trained: %s", exc)
        return {"status": "skipped", "reason": str(exc), "how": how,
                "seconds": round(time.time() - t0, 2)}
    return {"status": "trained", "how": how, "metrics": risk_metrics(res),
            "positive_rate": res["positive_rate"], "n_rows": res["n_rows"],
            "panel_days": res["panel_days"], "result": res, "seconds": round(time.time() - t0, 2)}


def train_stockout_bootstrap(cfg: Config, ds: Dataset, T: int) -> dict:
    """Panel over ``T - panel_days .. T`` with a forecast model fitted at the panel start."""
    from ..ml.segmentation import Segmenter
    from ..ml.stockout import _settings, build_panel
    from ..models.lgbm import ForecastModel
    t0 = time.time()
    st = _settings(cfg)
    start = max(T - st["panel_days"], 0)
    min_start = T - st["H"] - 2 * int(cfg["backtest"].get("horizon", 28))
    if start < 120 or start > min_start:
        return {"status": "skipped", "reason": f"not enough history for a panel ending d_{T}"}
    model = ForecastModel.from_config(cfg).fit(ds.truncate(start), cutoff=start)
    seg = Segmenter.from_config(cfg).fit(ds.sales[:, :start])
    panel = build_panel(cfg, ds.truncate(T), start, T, model, seg, _stride(cfg))
    out = _finish(cfg, panel, seg, t0, f"bootstrap panel d_{start}..d_{T}")
    out["panel_timings"] = panel.attrs.get("timings")
    return out


def train_stockout_retrain(cfg: Config, ds: Dataset, T: int, cand_bt) -> dict:
    """Append a panel chunk replayed over ``cand_bt.cutoff_day .. T`` and refit the classifier."""
    from ..ml.segmentation import Segmenter
    from ..ml.stockout import _settings, build_panel, merge_panels
    t0 = time.time()
    st = _settings(cfg)
    prev = load_classifier(cfg)
    seg = prev.segmenter if prev is not None and prev.segmenter is not None else \
        Segmenter.from_config(cfg).fit(ds.sales[:, :cand_bt.cutoff_day])
    chunk = build_panel(cfg, ds.truncate(T), int(cand_bt.cutoff_day), T, cand_bt, seg, _stride(cfg))
    old = pd.read_parquet(panel_path(cfg)) if panel_path(cfg).exists() else None
    panel = merge_panels(old, chunk, st["panel_days"])
    out = _finish(cfg, panel, seg, t0, f"retrain chunk d_{cand_bt.cutoff_day}..d_{T} appended")
    out["chunk_rows"] = int(len(chunk))
    return out


def stockout_probabilities(cfg: Config, ds: Dataset, d: int, inv, pred: pd.DataFrame,
                           review_anchor: int, clf=None) -> np.ndarray | None:
    """P(stockout within horizon) per series at the end of ``d`` (after today's order)."""
    from ..ml.stockout import risk_features
    clf = clf if clf is not None else load_classifier(cfg)
    if clf is None:
        return None
    feats = risk_features(cfg, ds, d, inv, pred, clf.segmenter, review_anchor=review_anchor)
    return clf.predict_proba(feats)
