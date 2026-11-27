"""Rolling-origin backtest: LightGBM vs seasonal naive vs 28-day moving average.

Fold ``k`` (k = folds..1) uses origin ``end_day - k * horizon``: the model is
refitted on data up to the origin and scored on the next ``horizon`` days.
WRMSSE scales and weights come from the data known at the origin only.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..data.dataset import Dataset
from ..models.baselines import moving_average, seasonal_naive_interval
from ..models.lgbm import ForecastModel
from ..models.tracking import git_commit, start_run
from .metrics import WRMSSE, coverage, wape

log = logging.getLogger(__name__)

PRED_COLS = ["row", "d", "y", "point", "q10", "q50", "q90", "snaive", "snaive_lo", "snaive_hi", "ma28"]


@dataclass
class WindowResult:
    origin: int
    metrics: dict      # {"lgbm": {...}, "snaive": {...}, "ma28": {...}}
    predictions: pd.DataFrame  # PRED_COLS

    def to_dict(self) -> dict:
        return {"origin": self.origin, "metrics": self.metrics}


def _model_metrics(scorer: WRMSSE, y: np.ndarray, point: np.ndarray,
                   lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
    total, per_level = scorer.score(y, point)
    return {"wrmsse": total, "wape": wape(y, point),
            "coverage": None if lo is None else coverage(y, lo, hi),
            "per_level": per_level}


def evaluate_window(model: ForecastModel | None, ds: Dataset, origin: int,
                    horizon: int = 28) -> WindowResult:
    """Score ``model`` (and the baselines) on days ``origin+1 .. origin+horizon``.

    ``ds`` must hold actuals for those days; ``model`` must be fitted with a
    cut-off ``<= origin`` (``None`` scores the baselines only).
    """
    if ds.last_day < origin + horizon:
        raise ValueError(f"need actuals to d_{origin + horizon}, data ends at d_{ds.last_day}")
    if model is not None and model.cutoff_day is not None and model.cutoff_day > origin:
        raise ValueError(f"model cut-off d_{model.cutoff_day} is after origin d_{origin}")
    hist = ds.truncate(origin)
    n, H = ds.n_series, horizon
    y = ds.sales[:, origin:origin + H].astype(np.float64)
    scorer = WRMSSE(hist.meta, hist.sales, hist.prices)

    sn_lo, sn, sn_hi = seasonal_naive_interval(hist.sales, H)
    ma = moving_average(hist.sales, H, 28)
    metrics = {"snaive": _model_metrics(scorer, y, sn, sn_lo, sn_hi),
               "ma28": _model_metrics(scorer, y, ma)}

    days = np.arange(origin + 1, origin + H + 1)
    pred = pd.DataFrame({"row": np.repeat(np.arange(n), H), "d": np.tile(days, n),
                         "y": y.reshape(-1)})
    for c in ["point", "q10", "q50", "q90"]:
        pred[c] = np.nan
    if model is not None:
        fc = model.forecast(ds, origin, H)
        raw = model.forecast(ds, origin, H, calibrated=False) if model.interval_scale else fc
        mats = {c: ForecastModel.to_matrix(fc, c, n).astype(np.float64)
                for c in ["point", "q10", "q50", "q90"]}
        m = _model_metrics(scorer, y, mats["point"], mats["q10"], mats["q90"])
        m["wape_q50"] = wape(y, mats["q50"])
        m["coverage_raw"] = coverage(y, ForecastModel.to_matrix(raw, "q10", n),
                                     ForecastModel.to_matrix(raw, "q90", n))
        m["below_q10"] = float(np.mean(y < mats["q10"]))
        m["above_q90"] = float(np.mean(y > mats["q90"]))
        metrics = {"lgbm": m, **metrics}
        for c in ["point", "q10", "q50", "q90"]:
            pred[c] = mats[c].reshape(-1)
    pred["snaive"] = sn.reshape(-1)
    pred["snaive_lo"] = sn_lo.reshape(-1)
    pred["snaive_hi"] = sn_hi.reshape(-1)
    pred["ma28"] = ma.reshape(-1)
    pred = pred.astype({c: np.float32 for c in PRED_COLS[2:]})
    return WindowResult(origin=origin, metrics=metrics, predictions=pred[PRED_COLS])


def _mean(values) -> float | None:
    vals = [v for v in values if v is not None and v == v]
    return float(np.mean(vals)) if vals else None


def run_backtest(cfg, ds: Dataset, end_day: int | None = None, folds: int | None = None) -> dict:
    """Rolling-origin backtest; writes ``reports/backtest.json`` and
    ``reports/backtest_predictions.parquet`` and logs the run to MLflow."""
    end_day = int(end_day or ds.last_day)
    folds = int(folds or cfg["backtest"].get("folds", 3))
    H = int(cfg["backtest"].get("horizon", 28))
    if end_day > ds.last_day:
        raise ValueError(f"end_day d_{end_day} is after the data end d_{ds.last_day}")
    ds = ds.truncate(end_day)
    origins = [end_day - k * H for k in range(folds, 0, -1)]
    reports = cfg.paths.reports
    reports.mkdir(parents=True, exist_ok=True)

    fold_out, preds, train_secs = [], [], []
    commit = git_commit()
    with start_run(cfg, "backtest") as run:
        proto = ForecastModel.from_config(cfg)
        run.log_params({"model": "lightgbm", "folds": folds, "horizon": H, "end_day": end_day,
                        "origins": origins, "n_series": ds.n_series,
                        "num_boost_round": proto.num_boost_round, "train_window": proto.train_window,
                        "quantiles": list(proto.quantiles),
                        "tweedie_variance_power": proto.tweedie_variance_power,
                        "calibration": proto.calibration.get("method"),
                        "calibration_target": proto.calibration.get("target"),
                        "lags": list(proto.spec.lags), "windows": list(proto.spec.windows),
                        **{f"p_{k}": v for k, v in proto.params.items()}})
        run.set_tags({"git_commit": commit, "data_cutoff_day": str(end_day),
                      "data_cutoff_date": str(pd.Timestamp(ds.date_of(end_day)).date()),
                      "stage": "backtest"})
        for i, origin in enumerate(origins, start=1):
            t0 = time.time()
            model = ForecastModel.from_config(cfg).fit(ds, cutoff=origin)
            secs = time.time() - t0
            train_secs.append(secs)
            res = evaluate_window(model, ds, origin, H)
            m = res.metrics
            log.info("fold %d origin d_%d: lgbm %.4f snaive %.4f ma28 %.4f cov %.3f (%.0fs)", i,
                     origin, m["lgbm"]["wrmsse"], m["snaive"]["wrmsse"], m["ma28"]["wrmsse"],
                     m["lgbm"]["coverage"], secs)
            fold_out.append({
                "fold": i, "origin": origin,
                "cutoff_date": str(pd.Timestamp(ds.date_of(origin)).date()),
                "test_start": str(pd.Timestamp(ds.date_of(origin + 1)).date()),
                "test_end": str(pd.Timestamp(ds.date_of(origin + H)).date()),
                "train_seconds": secs, "n_train_rows": model.n_train_rows,
                "calibration": model.calibration_info, "metrics": m,
            })
            run.log_metrics({f"fold{i}_{name}_{k}": v for name, mm in m.items()
                             for k, v in mm.items() if k != "per_level"})
            p = res.predictions.copy()
            p.insert(0, "fold", i)
            p.insert(1, "origin", origin)
            preds.append(p)

        def avg(model_name, key):
            return _mean(f["metrics"][model_name].get(key) for f in fold_out)

        mean = {"lgbm_wrmsse": avg("lgbm", "wrmsse"), "snaive_wrmsse": avg("snaive", "wrmsse"),
                "ma28_wrmsse": avg("ma28", "wrmsse"), "lgbm_wape": avg("lgbm", "wape"),
                "snaive_wape": avg("snaive", "wape"), "ma28_wape": avg("ma28", "wape"),
                "lgbm_coverage": avg("lgbm", "coverage"),
                "lgbm_coverage_raw": avg("lgbm", "coverage_raw"),
                "snaive_coverage": avg("snaive", "coverage")}
        mean["improvement_pct"] = (100.0 * (1 - mean["lgbm_wrmsse"] / mean["snaive_wrmsse"])
                                   if mean["snaive_wrmsse"] else None)
        beats = all(f["metrics"]["lgbm"]["wrmsse"] < f["metrics"]["snaive"]["wrmsse"]
                    for f in fold_out)
        result = {"folds": fold_out, "mean": mean, "n_series": int(ds.n_series),
                  "train_seconds": float(sum(train_secs)), "horizon": H, "end_day": end_day,
                  "lgbm_beats_snaive_all_folds": beats, "git_commit": commit,
                  "mlflow_run_id": run.run_id}

        (reports / "backtest.json").write_text(json.dumps(result, indent=2, default=_json_default),
                                               encoding="utf-8")
        pd.concat(preds, ignore_index=True).to_parquet(reports / "backtest_predictions.parquet",
                                                       index=False)
        run.log_metrics({**{k: v for k, v in mean.items()}, "train_seconds": result["train_seconds"],
                         "n_series": ds.n_series})
        run.log_artifacts(reports, "reports")
    log.info("backtest: lgbm %.4f vs snaive %.4f (%.1f%% better), coverage %.3f",
             mean["lgbm_wrmsse"], mean["snaive_wrmsse"], mean["improvement_pct"] or 0.0,
             mean["lgbm_coverage"] or float("nan"))
    return result


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serialisable: {type(o)}")
