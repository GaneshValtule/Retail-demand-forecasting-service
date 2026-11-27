"""Shared helpers for the ML layer: backtest folds with cached features and a
point-only (Tweedie) LightGBM fit.

The segmentation experiment and the tuner only need the point model, so they
skip the quantile/calibration boosters of :class:`ForecastModel`. Training
uses exactly the same feature rows (``features.build.training_rows``), the
same LightGBM settings (``deterministic``, ``force_row_wise``, seed) and the
same post-processing (clip at 0, zero when not on sale) as
``ForecastModel``, so WRMSSE numbers are comparable with ``run_backtest``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..data.dataset import Dataset
from ..evaluation.metrics import WRMSSE
from ..features.build import (CATEGORICAL, FeatureSpec, build_features, category_codes,
                              event_codes, training_rows)


def fold_origins(end_day: int, folds: int, horizon: int) -> list[int]:
    """Rolling origins ``end_day - k * horizon`` for k = folds..1 (same as run_backtest)."""
    return [int(end_day - k * horizon) for k in range(int(folds), 0, -1)]


def model_settings(cfg) -> dict:
    """Default point-model settings from the config: params, rounds, Tweedie power, seed."""
    m = cfg["model"]
    return {"params": dict(m["params"]), "num_boost_round": int(m["num_boost_round"]),
            "tweedie_variance_power": float(m["tweedie_variance_power"]), "seed": int(m["seed"])}


@dataclass
class Fold:
    origin: int
    horizon: int
    feats: list[str]
    train: pd.DataFrame        # training rows (features + y + row + d)
    test: pd.DataFrame         # features for origin+1..origin+H, all series (row-major)
    y: np.ndarray              # [N, H] actuals
    on_sale: np.ndarray        # [N * H] bool, price known
    scorer: WRMSSE
    n_series: int

    def to_matrix(self, values: np.ndarray) -> np.ndarray:
        return np.asarray(values, dtype=np.float64).reshape(self.n_series, self.horizon)


def prepare_fold(cfg, ds: Dataset, origin: int, horizon: int, spec: FeatureSpec | None = None,
                 window: int | None | str = "config", exclude: pd.DataFrame | None = None) -> Fold:
    """Features for one rolling-origin fold; everything uses data up to ``origin`` only."""
    if ds.last_day < origin + horizon:
        raise ValueError(f"need actuals to d_{origin + horizon}, data ends at d_{ds.last_day}")
    spec = spec or FeatureSpec.from_config(cfg)
    if window == "config":
        window = cfg["features"]["train_window_days"]
    hist = ds.truncate(origin)
    codes, ev = category_codes(ds.meta), event_codes(ds.calendar)
    # same feature set as the production model (segment feature when configured)
    from ..models.lgbm import ForecastModel
    proto = ForecastModel.from_config(cfg)
    seg = proto._fit_segmenter(ds, origin)
    feats = spec.feature_names + (["segment"] if seg is not None else [])
    train = training_rows(ds, origin, spec, window, codes, ev, exclude=exclude, segmenter=seg)
    days = np.arange(origin + 1, origin + horizon + 1)
    test = build_features(hist, days, spec, codes, ev, seg)
    y = ds.sales[:, origin:origin + horizon].astype(np.float64)
    return Fold(origin=origin, horizon=horizon, feats=feats, train=train, test=test,
                y=y, on_sale=test["price"].notna().to_numpy(),
                scorer=WRMSSE(hist.meta, hist.sales, hist.prices), n_series=ds.n_series)


def lgb_dataset(df: pd.DataFrame, feats: list[str], max_bin: int = 255) -> lgb.Dataset:
    # feature_pre_filter=False lets one binned Dataset serve trials with different min_data_in_leaf.
    return lgb.Dataset(df[feats], df["y"].to_numpy(),
                       categorical_feature=[c for c in CATEGORICAL if c in feats],
                       params={"max_bin": max_bin, "verbose": -1, "feature_pre_filter": False},
                       free_raw_data=False)


def train_point(data: lgb.Dataset, params: dict, num_boost_round: int,
                tweedie_variance_power: float, seed: int) -> lgb.Booster:
    p = {**params, "objective": "tweedie", "tweedie_variance_power": float(tweedie_variance_power),
         "seed": int(seed), "deterministic": True, "force_row_wise": True, "verbose": -1}
    return lgb.train(p, data, num_boost_round=int(num_boost_round))


def predict_point(booster: lgb.Booster, X: pd.DataFrame, on_sale: np.ndarray,
                  num_threads: int = 0) -> np.ndarray:
    p = np.clip(booster.predict(X, num_threads=num_threads), 0, None)
    return np.where(on_sale, p, 0.0)


def json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: Path, obj) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=json_default), encoding="utf-8")
    return path


def ml_cfg(cfg, section: str) -> dict:
    """``cfg["ml"][section]`` or ``{}`` when the config has no ml section."""
    try:
        return dict((cfg.raw.get("ml") or {}).get(section) or {})
    except AttributeError:
        return {}
