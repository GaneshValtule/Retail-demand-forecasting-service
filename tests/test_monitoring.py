import datetime as dt
from dataclasses import replace

import numpy as np
import pandas as pd

from retail_forecast.monitoring.drift import SALES_BINS, drift_report, psi, quantile_bins
from retail_forecast.monitoring.live import daily_error_rows, rolling_metrics

TH = {"psi_warning": 0.10, "psi_critical": 0.25}


def test_psi_identical_is_zero_and_shift_is_large():
    rng = np.random.default_rng(0)
    a = rng.poisson(2.0, 20000)
    assert psi(a, a, SALES_BINS) < 1e-9
    b = rng.poisson(2.0, 20000)
    assert psi(a, b, SALES_BINS) < 0.01          # same distribution, new sample
    c = rng.poisson(8.0, 20000)
    assert psi(a, c, SALES_BINS) > 0.25          # shifted


def test_psi_price_quantile_bins_and_empty_bins():
    rng = np.random.default_rng(1)
    ref = rng.uniform(1, 5, 5000)
    bins = quantile_bins(ref)
    assert np.isinf(bins[0]) and np.isinf(bins[-1]) and len(bins) == 11
    assert psi(ref, ref, bins) < 1e-9
    assert psi(ref, ref * 1.5, bins) > 0.25
    # all mass in one bin: epsilon keeps it finite
    assert np.isfinite(psi(np.zeros(100), np.full(100, 50.0), SALES_BINS))
    assert np.isnan(psi([], [1, 2], SALES_BINS))


def test_drift_report(ds):
    rows = drift_report(ds, (ds.last_day - 364, ds.last_day), (ds.last_day - 364, ds.last_day), TH)
    assert [r["feature"] for r in rows] == ["sales", "price"]
    assert all(r["psi"] < 1e-9 and r["status"] == "ok" for r in rows)
    shifted = ds.sales.copy()
    shifted[:, -28:] = shifted[:, -28:] * 4 + 3
    prices = ds.prices.copy()
    prices[:, ds.last_day - 28:ds.last_day] *= 2
    ds2 = replace(ds, sales=shifted, prices=prices)
    rows = {r["feature"]: r for r in drift_report(ds2, (ds.last_day - 400, ds.last_day - 36),
                                                  (ds.last_day - 27, ds.last_day), TH)}
    assert rows["sales"]["status"] == "critical"
    assert rows["price"]["status"] == "critical"


def test_daily_error_and_rolling_metrics():
    meta = pd.DataFrame({"store_id": ["A", "A", "B"], "item_id": ["x", "y", "x"]})
    actual = np.array([2.0, 0.0, 5.0])
    fc = pd.DataFrame({"store_id": ["A", "A", "B"], "item_id": ["x", "y", "x"],
                       "point": [1.0, 1.0, 5.0], "q10": [0.0, 0.5, 4.0], "q90": [3.0, 2.0, 6.0],
                       "model_version": "v0001"})
    day = dt.date(2016, 1, 10)
    rows = daily_error_rows(day, meta, actual, fc).set_index("store_id")
    assert rows.loc["A", "abs_error"] == 2.0 and rows.loc["A", "actual"] == 2.0
    assert rows.loc["A", "n"] == 2 and rows.loc["A", "n_covered"] == 1   # y=0 < q10=0.5
    assert rows.loc["B", "abs_error"] == 0.0 and rows.loc["B", "n_covered"] == 1
    assert daily_error_rows(day, meta, actual, fc.iloc[:0]).empty

    hist = pd.DataFrame({
        "date": [day - dt.timedelta(days=k) for k in range(30)],
        "store_id": "A", "abs_error": 1.0, "actual": [10.0 if k < 7 else 2.0 for k in range(30)],
        "n": 10, "n_covered": 8})
    m = rolling_metrics(hist, day)
    assert np.isclose(m["wape_7d"], 7 / 70)
    assert np.isclose(m["wape_28d"], 28 / (70 + 21 * 2))
    assert np.isclose(m["coverage_28d"], 0.8)
    assert rolling_metrics(hist.iloc[:0], day) == {"wape_7d": None, "wape_28d": None,
                                                   "coverage_28d": None}
