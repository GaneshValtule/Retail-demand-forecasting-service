import json
from dataclasses import replace

import numpy as np
import pytest

from retail_forecast.ml.segmentation import Segmenter, per_segment_experiment, window_stats


def test_window_stats_hand_example():
    sales = np.array([[0, 2, 4, 0, 6],
                      [1, 1, 1, 1, 1],
                      [0, 0, 0, 0, 0]], dtype=np.float32)
    st = window_stats(sales, 4, 3)                      # days 2..4
    np.testing.assert_allclose(st["mean"], [2.0, 1.0, 0.0])
    np.testing.assert_allclose(st["zero_share"], [1 / 3, 0.0, 1.0])
    np.testing.assert_allclose(st["cv"], [np.sqrt(8 / 3) / 2, 0.0, 0.0])
    assert np.isnan(window_stats(sales, 2, 3)["mean"]).all()   # starts before day 1
    assert np.isnan(window_stats(sales, 6, 3)["mean"]).all()   # ends after the data
    multi = window_stats(sales, np.array([3, 4, 5]), 3)
    assert multi["mean"].shape == (3, 3)
    np.testing.assert_allclose(multi["mean"][:, 1], st["mean"])
    np.testing.assert_allclose(multi["mean"][0], [2.0, 2.0, 10 / 3])


def test_segmenter_deterministic_ordered_and_round_trip(ds):
    a = Segmenter(n_clusters=4, window=364, seed=42).fit(ds.sales)
    b = Segmenter(n_clusters=4, window=364, seed=42).fit(ds.sales)
    assert a.labels == b.labels and len(set(a.labels)) == 4
    np.testing.assert_array_equal(a.label_series(ds.sales), b.label_series(ds.sales))
    assert np.all(np.diff(a.centers_raw[:, 0]) > 0)            # code 0 = slowest
    assert sum(a.counts) == ds.n_series
    names = a.label_series(ds.sales)
    assert set(names) <= set(a.labels)
    # slowest segment really sells less than the fastest one
    st = window_stats(ds.sales, ds.last_day, 364)
    assert st["mean"][names == a.labels[0]].mean() < st["mean"][names == a.labels[-1]].mean()
    c = Segmenter.from_dict(json.loads(json.dumps(a.to_dict())))
    np.testing.assert_array_equal(c.label_series(ds.sales), names)
    # assign keeps shape, NaN in -> NaN out
    codes = c.assign(np.array([[1.0, np.nan]]), np.array([[0.1, 0.1]]), np.array([[0.5, 0.5]]))
    assert codes.shape == (1, 2) and np.isfinite(codes[0, 0]) and np.isnan(codes[0, 1])


def test_segment_assignment_is_leakage_safe(ds):
    seg = Segmenter(n_clusters=3, window=364).fit(ds.sales[:, :500])
    t = 520
    base = seg.codes_at(ds.sales, t)
    sales = ds.sales.copy()
    sales[:, t:] = np.random.default_rng(0).poisson(50, size=sales[:, t:].shape)
    np.testing.assert_array_equal(seg.codes_at(replace(ds, sales=sales).sales, t), base)
    # ... while changing day t itself can matter
    sales2 = ds.sales.copy()
    sales2[:, t - 200:t] = 0
    assert not np.array_equal(seg.codes_at(sales2, t), base)


def test_per_segment_experiment_writes_reports(cfg, ds):
    cfg.raw["ml"]["segmentation"]["n_clusters"] = 2
    res = per_segment_experiment(cfg, ds, folds=2, num_boost_round=20, min_train_rows=200)
    assert len(res["folds"]) == 2
    for k in ["global_wrmsse", "per_segment_wrmsse", "global_wape", "per_segment_wape"]:
        assert np.isfinite(res["mean"][k]) and res["mean"][k] > 0
    assert res["winner"] in {"global", "per_segment"}
    assert len(res["segments"]) == 2
    for v in res["segments"].values():
        assert {"global_wrmsse", "per_segment_wrmsse", "snaive_wrmsse"} <= set(v)
    saved = json.loads((cfg.paths.reports / "segmentation.json").read_text(encoding="utf-8"))
    assert saved["mean"]["global_wrmsse"] == pytest.approx(res["mean"]["global_wrmsse"])
    md = (cfg.paths.reports / "segmentation.md").read_text(encoding="utf-8")
    assert "Error per segment" in md and "Winner" in md
