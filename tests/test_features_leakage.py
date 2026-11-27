"""Leakage tests: no feature for day d may use sales newer than d - 28."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from retail_forecast.features.build import FeatureSpec, build_features, training_rows
from retail_forecast.models.lgbm import ForecastModel


def _perturbed(ds, last_allowed_day, rng):
    """Copy of ds where every sale after ``last_allowed_day`` is random noise."""
    sales = ds.sales.copy()
    future = sales[:, last_allowed_day:]            # column j holds day j + 1
    sales[:, last_allowed_day:] = rng.poisson(7.0, size=future.shape).astype(np.float32)
    return replace(ds, sales=sales)


def test_feature_rows_ignore_sales_newer_than_d_minus_28(ds):
    spec = FeatureSpec()
    feats = spec.feature_names
    rng = np.random.default_rng(0)
    days = np.arange(1, ds.last_day + spec.min_lag + 1)   # every buildable day, incl. the future
    base = build_features(ds, days, spec)
    d_col = base["d"].to_numpy()
    checked = 0
    for d in list(range(spec.min_lag + 1, ds.last_day + spec.min_lag + 1, 17)) + [ds.last_day + 1]:
        if d - spec.min_lag >= ds.last_day:
            continue  # nothing newer than d-28 exists to perturb
        pert = build_features(_perturbed(ds, d - spec.min_lag, rng), days, spec)
        rows = d_col == d
        pd.testing.assert_frame_equal(base.loc[rows, feats].reset_index(drop=True),
                                      pert.loc[rows, feats].reset_index(drop=True),
                                      check_exact=True, obj=f"features for d_{d}")
        checked += 1
    assert checked > 30


def test_leakage_test_is_sensitive(ds):
    """Perturbing day d-28 itself must change the features of day d."""
    spec = FeatureSpec()
    d = 400
    base = build_features(ds, np.array([d]), spec)
    pert = build_features(_perturbed(ds, d - spec.min_lag - 1, np.random.default_rng(1)),
                          np.array([d]), spec)
    assert not np.allclose(base["lag_28"], pert["lag_28"], equal_nan=True)


def test_build_features_refuses_days_needing_unknown_data(ds):
    spec = FeatureSpec()
    build_features(ds, np.array([ds.last_day + spec.min_lag]), spec)  # last allowed day
    with pytest.raises(ValueError):
        build_features(ds, np.array([ds.last_day + spec.min_lag + 1]), spec)
    with pytest.raises(ValueError):
        build_features(ds, np.array([200]), FeatureSpec(lags=(7, 28)))


def test_training_rows_use_only_data_to_cutoff(ds):
    spec = FeatureSpec()
    cutoff = 500
    a = training_rows(ds, cutoff, spec, window=200)
    b = training_rows(_perturbed(ds, cutoff, np.random.default_rng(2)), cutoff, spec, window=200)
    assert a["d"].max() == cutoff
    pd.testing.assert_frame_equal(a, b, check_exact=True)


def test_forecast_ignores_data_after_origin(cfg, ds):
    model = ForecastModel.from_config(cfg)
    model.calibration = {"method": "none"}
    origin = ds.last_day - 28
    model.fit(ds, origin)
    a = model.forecast(ds, origin)
    b = model.forecast(_perturbed(ds, origin, np.random.default_rng(3)), origin)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    with pytest.raises(ValueError):
        model.forecast(ds, origin, horizon=29)


def test_segment_feature_ignores_sales_newer_than_d_minus_28(ds):
    """The K-means segment feature (window ending at d - 28) is leakage-safe too."""
    from retail_forecast.ml.segmentation import Segmenter
    spec = FeatureSpec()
    seg = Segmenter(n_clusters=3, window=364).fit(ds.sales[:, :450])
    rng = np.random.default_rng(2)
    days = np.arange(400, ds.last_day + spec.min_lag + 1)
    base = build_features(ds, days, spec, segmenter=seg)
    assert "segment" in base and base["segment"].notna().all()
    checked = 0
    for d in range(400, ds.last_day + spec.min_lag + 1, 23):
        if d - spec.min_lag >= ds.last_day:
            continue
        pert = build_features(_perturbed(ds, d - spec.min_lag, rng), days, spec, segmenter=seg)
        rows = base["d"].to_numpy() == d
        np.testing.assert_array_equal(base.loc[rows, "segment"], pert.loc[rows, "segment"])
        checked += 1
    assert checked >= 10
    # sensitivity: wiping the 200 days before d - 28 moves some series to another segment
    d = 600
    wiped = ds.sales.copy()
    wiped[:, d - spec.min_lag - 200:d - spec.min_lag] = 0
    a = build_features(ds, np.array([d]), spec, segmenter=seg)["segment"]
    b = build_features(replace(ds, sales=wiped), np.array([d]), spec, segmenter=seg)["segment"]
    assert not np.array_equal(a, b)
