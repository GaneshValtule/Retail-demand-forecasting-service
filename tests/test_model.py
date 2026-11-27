import numpy as np
import pandas as pd
import pytest

from retail_forecast.models.baselines import moving_average, seasonal_naive, seasonal_naive_interval
from retail_forecast.models.calibration import apply_interval_scale, fit_interval_scale
from retail_forecast.models.lgbm import ForecastModel


def test_fit_forecast_save_load(cfg, ds, tmp_path):
    origin = ds.last_day - 28
    model = ForecastModel.from_config(cfg)
    assert model.calibration["method"] == "holdout"          # default when config has no key
    model.fit(ds, origin)
    assert model.cutoff_day == origin and model.n_train_rows > 0
    assert set(model.boosters) == {"point", "q10", "q50", "q90"}
    assert model.interval_scale is not None
    info = model.calibration_info
    assert info["origin"] == origin - 28 and info["n"] == ds.n_series * 28

    fc = model.forecast(ds, origin)
    assert len(fc) == ds.n_series * 28
    assert list(fc.columns) == ["row", "d", "y", "point", "q10", "q50", "q90"]
    assert fc["d"].min() == origin + 1 and fc["d"].max() == origin + 28
    vals = fc[["point", "q10", "q50", "q90"]].to_numpy()
    assert np.isfinite(vals).all() and (vals >= 0).all()
    assert (fc["q10"] <= fc["q50"]).all() and (fc["q50"] <= fc["q90"]).all()
    assert fc["y"].isna().all()                                 # targets unknown at the origin

    raw = model.forecast(ds, origin, calibrated=False)
    pd.testing.assert_series_equal(raw["point"], fc["point"])
    pd.testing.assert_series_equal(raw["q50"], fc["q50"])
    assert (raw["q10"] <= raw["q50"]).all() and (raw["q50"] <= raw["q90"]).all()

    mat = ForecastModel.to_matrix(fc, "q90", ds.n_series)
    assert mat.shape == (ds.n_series, 28) and not np.isnan(mat).any()

    model.save(tmp_path / "m")
    loaded = ForecastModel.load(tmp_path / "m")
    assert loaded.cutoff_day == origin and loaded.interval_scale == model.interval_scale
    pd.testing.assert_frame_equal(loaded.forecast(ds, origin), fc, check_exact=True)
    pd.testing.assert_frame_equal(loaded.forecast(ds), model.forecast(ds), check_exact=True)


def test_no_price_means_no_demand(cfg, ds):
    model = ForecastModel.from_config(cfg)
    model.calibration = {"method": "none"}
    origin = ds.last_day
    model.fit(ds, origin)
    ds2 = ds.subset(np.ones(ds.n_series, bool))
    ds2.prices = ds2.prices.copy()
    ds2.prices[0, origin:] = np.nan                       # series 0 delisted after the origin
    fc = model.forecast(ds2, origin)
    s0 = fc[fc["row"] == 0]
    assert (s0[["point", "q10", "q50", "q90"]].to_numpy() == 0).all()
    assert fc.loc[fc["row"] != 0, "point"].sum() > 0


def test_calibration_off_and_insample(cfg, ds):
    cfg.raw["model"]["calibration"] = {"method": "none"}
    m = ForecastModel.from_config(cfg).fit(ds)
    assert m.interval_scale is None and m.calibration_info is None
    cfg.raw["model"]["calibration"] = "insample"
    m = ForecastModel.from_config(cfg).fit(ds)
    assert m.calibration_info["method"] == "insample" and m.interval_scale["hi"] > 0
    cfg.raw["model"]["calibration"] = {"method": "bogus"}
    with pytest.raises(ValueError):
        ForecastModel.from_config(cfg)


def test_fit_interval_scale_hits_target():
    rng = np.random.default_rng(0)
    y = 10 + rng.normal(size=20000)
    lo, mid, hi = np.full_like(y, 7.5), np.full_like(y, 10.0), np.full_like(y, 12.5)  # ~99% wide
    scales, info = fit_interval_scale(y, lo, mid, hi, target=0.8)
    assert info["coverage_raw"] > 0.97
    assert info["coverage_calibrated"] == pytest.approx(0.8, abs=0.01)
    assert info["below_calibrated"] == pytest.approx(0.1, abs=0.01)
    assert scales["lo"] < 1 and scales["hi"] < 1


def test_fit_interval_scale_zero_heavy_counts():
    rng = np.random.default_rng(1)
    y = rng.poisson(0.5, size=20000).astype(float)
    lo, mid, hi = np.zeros_like(y), np.full_like(y, 0.4), np.full_like(y, 2.6)
    scales, info = fit_interval_scale(y, lo, mid, hi, target=0.8)
    # Lifting the zero lower bound would exclude every zero day: lower tail stays put.
    assert scales["lo"] >= 1.0
    assert info["coverage_calibrated"] >= 0.8
    a, b = apply_interval_scale(lo, mid, hi, scales["lo"], scales["hi"])
    assert (a <= mid).all() and (mid <= b).all() and (a >= 0).all()


def test_baselines():
    sales = np.arange(2 * 30, dtype=np.float32).reshape(2, 30)
    sn = seasonal_naive(sales, 10)
    assert sn.shape == (2, 10)
    np.testing.assert_array_equal(sn[:, :7], sales[:, -7:])
    np.testing.assert_array_equal(sn[:, 7:], sales[:, -7:-4])
    ma = moving_average(sales, 5, 28)
    np.testing.assert_allclose(ma[:, 0], sales[:, -28:].mean(axis=1))
    lo, p, hi = seasonal_naive_interval(sales, 28)
    assert (lo <= p).all() and (p <= hi).all() and (lo >= 0).all()
