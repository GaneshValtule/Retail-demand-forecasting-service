import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from retail_forecast.data.dataset import Dataset
from retail_forecast.ml.anomaly import (AnomalyDetector, exclusions_from_flags, load_exclusions,
                                        record_exclusions)


@pytest.fixture
def detector(cfg, ds_full):
    return AnomalyDetector.from_config(cfg).fit(ds_full, 640)


def test_flags_injected_spike_not_normal_days(detector, ds_full):
    d = 660
    normal = detector.score_day(ds_full, d)
    r = int(normal["expected"].idxmax())                 # a fast seller
    assert not normal.loc[r, "is_anomaly"]
    sales = ds_full.sales.copy()
    sales[r, d - 1] = 50 * max(normal.loc[r, "expected"], 1.0)
    spiked = detector.score_day(replace(ds_full, sales=sales), d)
    assert spiked.loc[r, "is_anomaly"]
    assert spiked.loc[r, "score"] > normal.loc[r, "score"]
    assert spiked["is_anomaly"].sum() <= 1 + normal["is_anomaly"].sum()
    # normal days: few flags overall (contamination 0.2%)
    flags = sum(detector.score_day(ds_full, day)["is_anomaly"].sum() for day in range(641, 701))
    assert flags <= 0.01 * 60 * ds_full.n_series
    assert set(spiked.columns) >= {"row", "score", "is_anomaly", "sales", "expected"}


def test_detector_refuses_days_it_was_fitted_on(detector, ds_full):
    with pytest.raises(ValueError):
        detector.score_day(ds_full, 640)
    with pytest.raises(ValueError):
        detector.score_store_days(ds_full, 600)


def test_fit_ignores_data_after_end_day(cfg, ds_full):
    a = AnomalyDetector.from_config(cfg).fit(ds_full, 640)
    sales = ds_full.sales.copy()
    sales[:, 640:] = 999
    b = AnomalyDetector.from_config(cfg).fit(replace(ds_full, sales=sales), 640)
    assert a.threshold == b.threshold and a.store_stats == b.store_stats


def test_store_day_check(detector, ds_full):
    d = 650
    ok = detector.score_store_days(ds_full, d)
    assert list(ok.columns) == ["store_id", "d", "score", "is_anomaly", "sales", "expected"]
    assert not ok["is_anomaly"].any()
    sales = ds_full.sales.copy()
    sales[(ds_full.meta["store_id"] == "CA_1").to_numpy(), d - 1] = 0   # a missing store load
    bad = detector.score_store_days(replace(ds_full, sales=sales), d).set_index("store_id")
    assert bad.loc["CA_1", "is_anomaly"] and not bad.loc["TX_1", "is_anomaly"]


def test_save_load_and_exclusions(cfg, detector, ds_full, tmp_path):
    p = detector.save(tmp_path / "det" / "anomaly.joblib")
    again = AnomalyDetector.load(p)
    pd.testing.assert_frame_equal(detector.score_day(ds_full, 670), again.score_day(ds_full, 670))

    items = detector.score_day(ds_full, 670).head(3).assign(is_anomaly=[True, False, True])
    stores = pd.DataFrame({"store_id": ["TX_1"], "d": [671], "score": [9.0], "is_anomaly": [True]})
    ex = exclusions_from_flags(ds_full, items, stores)
    n_tx = int((ds_full.meta["store_id"] == "TX_1").sum())
    assert len(ex) == 2 + n_tx and set(ex["kind"]) == {"item", "store_day"}
    assert load_exclusions(cfg).empty
    record_exclusions(cfg, ex)
    record_exclusions(cfg, ex.head(1))                   # duplicates are not added twice
    got = load_exclusions(cfg)
    assert len(got) == len(ex) and {"id", "d"} <= set(got.columns)
    assert got["d"].dtype == np.int64


def test_scores_3k_series_day_fast(cfg, ds_full):
    k = 80                                               # 40 x 80 = 3,200 series
    meta = pd.concat([ds_full.meta.assign(id=ds_full.meta["id"] + f"_{i}",
                                          store_id=ds_full.meta["store_id"] + f"_{i % 4}")
                      for i in range(k)], ignore_index=True)
    big = Dataset(meta=meta, sales=np.tile(ds_full.sales, (k, 1)),
                  prices=np.tile(ds_full.prices, (k, 1)), calendar=ds_full.calendar)
    det = AnomalyDetector.from_config(cfg)
    det.history_days = 30
    det.fit(big, 640)
    t = time.perf_counter()
    out = det.score_day(big, 641)
    stores = det.score_store_days(big, 641)
    secs = time.perf_counter() - t
    assert len(out) == big.n_series and len(stores) == meta["store_id"].nunique()
    assert secs < 2.0, f"scoring one day took {secs:.2f}s"
