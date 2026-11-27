"""Global LightGBM models: one Tweedie point model and three quantile models.

Interval calibration (optional, ``model.calibration`` in the config)
-------------------------------------------------------------------
``method``:

* ``none``     raw quantile models.
* ``holdout``  (default) before the final fit, the quantile models are also
  trained to ``cutoff - window`` and forecast the ``window`` days up to the
  cut-off from that origin, exactly like a live forecast. A scale factor for
  the q10-q90 range is fitted there so coverage hits ``target`` (see
  :mod:`.calibration`). Uses only data up to the cut-off; costs three extra
  boosters.
* ``insample`` same, but scores the final models on their own last ``window``
  training days. Free, but in-sample.

Keys (all optional): ``method``, ``target`` (0.8), ``window`` (28).
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.dataset import Dataset
from ..features.build import (CATEGORICAL, FeatureSpec, build_features, category_codes,
                              event_codes, training_rows)
from .calibration import apply_interval_scale, fit_interval_scale

log = logging.getLogger(__name__)

CALIBRATION_METHODS = ("none", "holdout", "insample")
DEFAULT_CALIBRATION = {"method": "holdout", "target": 0.8, "window": 28}


def _qname(q: float) -> str:
    return f"q{int(round(q * 100))}"


def _calibration_settings(m: dict) -> dict:
    raw = m.get("calibration")
    if raw is None:
        raw = {}
    elif isinstance(raw, str):
        raw = {"method": raw}
    out = {**DEFAULT_CALIBRATION, **raw}
    out["method"] = str(out["method"] or "none").lower()
    if out["method"] not in CALIBRATION_METHODS:
        raise ValueError(f"model.calibration.method must be one of {CALIBRATION_METHODS}")
    out["target"] = float(out["target"])
    out["window"] = int(out["window"])
    return out


@dataclass
class ForecastModel:
    spec: FeatureSpec
    params: dict
    num_boost_round: int
    quantiles: tuple[float, ...] = (0.1, 0.5, 0.9)
    tweedie_variance_power: float = 1.1
    seed: int = 42
    train_window: int | None = 730
    boosters: dict[str, lgb.Booster] = field(default_factory=dict)
    codes: dict | None = None
    ev_codes: dict | None = None
    cutoff_day: int | None = None
    train_seconds: float | None = None
    n_train_rows: int | None = None
    calibration: dict = field(default_factory=lambda: {**DEFAULT_CALIBRATION, "method": "none"})
    interval_scale: dict | None = None       # fitted {"lo", "hi"}; None = not calibrated
    calibration_info: dict | None = None
    # Demand-segment feature (ml/segmentation.py): settings {n_clusters, window, seed} or None
    # = no segment feature. ``segmenter`` is fitted at every cut-off on data up to it.
    segmentation: dict | None = None
    segmenter: object | None = None
    tuned: bool = False                      # params merged from reports/tuning.json

    @classmethod
    def from_config(cls, cfg) -> "ForecastModel":
        m = cfg["model"]
        params = dict(m["params"])
        rounds, tvp = int(m["num_boost_round"]), float(m["tweedie_variance_power"])
        ml = cfg.raw.get("ml") or {}
        tuned = False
        if (ml.get("tuning") or {}).get("enabled"):
            from ..ml.tuning import load_tuned_params
            best = load_tuned_params(cfg)
            if best:
                params.update(best["params"])
                rounds = int(best.get("num_boost_round", rounds))
                tvp = float(best.get("tweedie_variance_power", tvp))
                tuned = True
            else:
                log.warning("ml.tuning.enabled but no reports/tuning.json; using config params")
        seg_cfg = ml.get("segmentation") or {}
        segmentation = None
        if ml.get("segmentation") is not None and seg_cfg.get("as_feature", True):
            segmentation = {"n_clusters": int(seg_cfg.get("n_clusters", 4)),
                            "window": int(seg_cfg.get("window_days", 364)), "seed": int(m["seed"])}
        return cls(spec=FeatureSpec.from_config(cfg), params=params,
                   num_boost_round=rounds, quantiles=tuple(m["quantiles"]),
                   tweedie_variance_power=tvp, seed=int(m["seed"]),
                   train_window=cfg["features"]["train_window_days"],
                   calibration=_calibration_settings(m), segmentation=segmentation, tuned=tuned)

    # -- names ---------------------------------------------------------------
    @property
    def feature_names(self) -> list[str]:
        return self.spec.feature_names + (["segment"] if self.segmentation else [])

    def _fit_segmenter(self, ds: Dataset, cutoff: int):
        """Segmenter fitted on sales up to ``cutoff`` (None without the segment feature)."""
        if not self.segmentation:
            return None
        from ..ml.segmentation import Segmenter
        s = self.segmentation
        return Segmenter(n_clusters=int(s["n_clusters"]), window=int(s["window"]),
                         seed=int(s.get("seed", self.seed))).fit(ds.sales[:, :cutoff])

    @property
    def interval_names(self) -> tuple[str, str, str | None]:
        """(lower, upper, median-or-None) quantile column names."""
        qs = sorted(self.quantiles)
        mid = _qname(0.5) if any(abs(q - 0.5) < 1e-9 for q in qs) else None
        return _qname(qs[0]), _qname(qs[-1]), mid

    @property
    def objectives(self) -> dict[str, dict]:
        objs = {"point": {"objective": "tweedie",
                          "tweedie_variance_power": self.tweedie_variance_power}}
        for q in self.quantiles:
            objs[_qname(q)] = {"objective": "quantile", "alpha": q}
        return objs

    # -- training ------------------------------------------------------------
    def _train(self, ds: Dataset, cutoff: int, names: list[str], exclude: pd.DataFrame | None = None,
               segmenter=None) -> tuple[dict, int]:
        df = training_rows(ds, cutoff, self.spec, self.train_window, self.codes, self.ev_codes,
                           exclude=exclude, segmenter=segmenter)
        feats = self.feature_names
        X, y = df[feats], df["y"].to_numpy()
        log.info("training %s on %d rows (d_%d..d_%d)", names, len(df), df["d"].min(), cutoff)
        # Bin the data once and reuse it for all objectives.
        data = lgb.Dataset(X, y, categorical_feature=[c for c in CATEGORICAL if c in feats],
                           params={"max_bin": self.params.get("max_bin", 255), "verbose": -1},
                           free_raw_data=False)
        objs = self.objectives
        boosters = {}
        for name in names:
            params = {**self.params, **objs[name], "seed": self.seed, "deterministic": True,
                      "force_row_wise": True}
            boosters[name] = lgb.train(params, data, num_boost_round=self.num_boost_round)
        return boosters, len(df)

    def fit(self, ds: Dataset, cutoff: int | None = None,
            exclude: pd.DataFrame | None = None) -> "ForecastModel":
        """Fit on data up to ``cutoff``; ``exclude`` (columns ``id, d``) drops those item-days
        as training targets (e.g. anomalies, see ``ml.anomaly.load_exclusions``)."""
        cutoff = cutoff or ds.last_day
        t0 = time.time()
        self.codes = category_codes(ds.meta)
        self.ev_codes = event_codes(ds.calendar)
        self.interval_scale, self.calibration_info = None, None
        method = self.calibration.get("method", "none")
        window = min(int(self.calibration.get("window", 28)), self.spec.min_lag)
        lo, hi, mid = self.interval_names
        qnames = [n for n in self.objectives if n != "point"]

        if method == "holdout":
            origin = cutoff - window
            try:
                cal_seg = self._fit_segmenter(ds, origin)
                cal_boosters, _ = self._train(ds, origin, qnames, exclude, cal_seg)
            except ValueError as exc:  # too little history before the calibration window
                log.warning("skipping interval calibration: %s", exc)
            else:
                raw = self._predict(cal_boosters, ds.truncate(origin),
                                    np.arange(origin + 1, cutoff + 1), cal_seg)
                raw["y"] = ds.sales[raw["row"].to_numpy(), raw["d"].to_numpy() - 1]
                self._fit_scale(raw, origin)

        self.segmenter = self._fit_segmenter(ds, cutoff)
        self.boosters, self.n_train_rows = self._train(ds, cutoff, list(self.objectives), exclude,
                                                       self.segmenter)

        if method == "insample":
            origin = cutoff - window
            raw = self._predict(self.boosters, ds.truncate(cutoff),
                                np.arange(origin + 1, cutoff + 1))
            self._fit_scale(raw, origin)

        self.cutoff_day = cutoff
        self.train_seconds = time.time() - t0
        return self

    def _fit_scale(self, raw: pd.DataFrame, origin: int) -> None:
        lo, hi, mid = self.interval_names
        m = raw[mid] if mid else (raw[lo] + raw[hi]) / 2
        target = float(self.calibration.get("target", 0.8))
        scales, info = fit_interval_scale(raw["y"], raw[lo], m, raw[hi], target)
        self.interval_scale = scales
        self.calibration_info = {"method": self.calibration.get("method"), "target": target,
                                 "origin": int(origin), "scale_lo": scales["lo"],
                                 "scale_hi": scales["hi"], **info}
        log.info("interval calibration: scales lo %.3f hi %.3f, coverage %.3f -> %.3f on %d rows",
                 scales["lo"], scales["hi"], info.get("coverage_raw", float("nan")),
                 info.get("coverage_calibrated", float("nan")), info["n"])

    # -- prediction ----------------------------------------------------------
    def _predict(self, boosters: dict, ds: Dataset, days: np.ndarray, segmenter=None) -> pd.DataFrame:
        seg = segmenter if segmenter is not None else self.segmenter
        if self.segmentation and seg is None:
            raise RuntimeError("model uses the segment feature but has no fitted segmenter")
        df = build_features(ds, days, self.spec, self.codes, self.ev_codes,
                            seg if self.segmentation else None)
        X = df[self.feature_names]
        out = df[["row", "d", "y"]].copy()
        on_sale = df["price"].notna().to_numpy()
        for name, booster in boosters.items():
            p = np.clip(booster.predict(X, num_threads=self.params.get("num_threads", 0)), 0, None)
            out[name] = np.where(on_sale, p, 0.0)  # no price = not on sale = no demand
        qcols = [c for c in (_qname(q) for q in sorted(self.quantiles)) if c in out]
        if len(qcols) > 1:
            out[qcols] = np.sort(out[qcols].to_numpy(), axis=1)  # no crossing quantiles
        return out

    def predict_days(self, ds: Dataset, days: np.ndarray, calibrated: bool = True) -> pd.DataFrame:
        """Predict for target ``days``; each needs data to ``day - min_lag``."""
        out = self._predict(self.boosters, ds, days)
        if calibrated and self.interval_scale is not None:
            lo, hi, mid = self.interval_names
            m = out[mid] if mid else (out[lo] + out[hi]) / 2
            out[lo], out[hi] = apply_interval_scale(out[lo], m, out[hi], self.interval_scale["lo"],
                                                    self.interval_scale["hi"])
        return out

    def forecast(self, ds: Dataset, origin: int | None = None, horizon: int = 28,
                 calibrated: bool = True) -> pd.DataFrame:
        """Forecast days ``origin+1 .. origin+horizon`` using data up to ``origin``.

        ``calibrated=False`` returns the raw quantile-model range.
        """
        origin = origin or ds.last_day
        if horizon > self.spec.min_lag:
            raise ValueError("horizon longer than min_lag would need unknown sales")
        return self.predict_days(ds.truncate(origin), np.arange(origin + 1, origin + horizon + 1),
                                 calibrated=calibrated)

    @staticmethod
    def to_matrix(pred: pd.DataFrame, col: str, n_series: int) -> np.ndarray:
        days = np.sort(pred["d"].unique())
        mat = np.full((n_series, len(days)), np.nan, dtype=np.float32)
        mat[pred["row"].to_numpy(), np.searchsorted(days, pred["d"].to_numpy())] = pred[col].to_numpy()
        return mat

    # -- persistence -------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        for name, b in self.boosters.items():
            b.save_model(str(path / f"{name}.txt"))
        meta = {
            "spec": {"min_lag": self.spec.min_lag, "lags": list(self.spec.lags),
                     "windows": list(self.spec.windows)},
            "params": self.params, "num_boost_round": self.num_boost_round,
            "quantiles": list(self.quantiles), "tweedie_variance_power": self.tweedie_variance_power,
            "seed": self.seed, "train_window": self.train_window, "codes": self.codes,
            "ev_codes": self.ev_codes, "cutoff_day": self.cutoff_day,
            "train_seconds": self.train_seconds, "n_train_rows": self.n_train_rows,
            "boosters": list(self.boosters), "calibration": self.calibration,
            "interval_scale": self.interval_scale, "calibration_info": self.calibration_info,
            "segmentation": self.segmentation, "tuned": self.tuned,
            "segmenter": self.segmenter.to_dict() if self.segmenter is not None else None,
        }
        (path / "model.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ForecastModel":
        path = Path(path)
        meta = json.loads((path / "model.json").read_text(encoding="utf-8"))
        s = meta["spec"]
        m = cls(spec=FeatureSpec(s["min_lag"], tuple(s["lags"]), tuple(s["windows"])),
                params=meta["params"], num_boost_round=meta["num_boost_round"],
                quantiles=tuple(meta["quantiles"]),
                tweedie_variance_power=meta["tweedie_variance_power"], seed=meta["seed"],
                train_window=meta["train_window"], codes=meta["codes"], ev_codes=meta["ev_codes"],
                cutoff_day=meta["cutoff_day"], train_seconds=meta["train_seconds"],
                n_train_rows=meta["n_train_rows"],
                calibration=meta.get("calibration") or {**DEFAULT_CALIBRATION, "method": "none"},
                interval_scale=meta.get("interval_scale"),
                calibration_info=meta.get("calibration_info"),
                segmentation=meta.get("segmentation"), tuned=bool(meta.get("tuned", False)))
        if meta.get("segmenter"):
            from ..ml.segmentation import Segmenter
            m.segmenter = Segmenter.from_dict(meta["segmenter"])
        m.boosters = {n: lgb.Booster(model_file=str(path / f"{n}.txt")) for n in meta["boosters"]}
        return m
