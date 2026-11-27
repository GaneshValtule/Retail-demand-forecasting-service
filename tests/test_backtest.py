import json

import numpy as np
import pandas as pd
import pytest

from retail_forecast.evaluation.backtest import PRED_COLS, evaluate_window, run_backtest
from retail_forecast.evaluation.error_analysis import run_error_analysis


def test_backtest_and_error_analysis(cfg, ds):
    res = run_backtest(cfg, ds)
    H = cfg.horizon
    assert len(res["folds"]) == 3
    assert [f["origin"] for f in res["folds"]] == [ds.last_day - k * H for k in (3, 2, 1)]
    for f in res["folds"]:
        m = f["metrics"]
        assert set(m) == {"lgbm", "snaive", "ma28"}
        for name in m:
            assert np.isfinite(m[name]["wrmsse"]) and m[name]["wrmsse"] > 0
            assert np.isfinite(m[name]["wape"])
            assert len(m[name]["per_level"]) == 12
        assert m["ma28"]["coverage"] is None
        assert 0 <= m["lgbm"]["coverage"] <= 1 and 0 <= m["snaive"]["coverage"] <= 1
        assert f["calibration"] is not None
    mean = res["mean"]
    for k in ["lgbm_wrmsse", "snaive_wrmsse", "ma28_wrmsse", "improvement_pct", "lgbm_wape",
              "snaive_wape", "lgbm_coverage", "snaive_coverage"]:
        assert mean[k] is not None and np.isfinite(mean[k]), k
    assert res["n_series"] == ds.n_series and res["train_seconds"] > 0
    assert mean["lgbm_wrmsse"] < mean["snaive_wrmsse"]        # synthetic data is learnable

    reports = cfg.paths.reports
    saved = json.loads((reports / "backtest.json").read_text(encoding="utf-8"))
    assert saved["mean"]["lgbm_wrmsse"] == pytest.approx(mean["lgbm_wrmsse"])
    pred = pd.read_parquet(reports / "backtest_predictions.parquet")
    assert len(pred) == 3 * ds.n_series * H
    assert set(PRED_COLS + ["fold"]) <= set(pred.columns)
    assert sorted(pred["fold"].unique()) == [1, 2, 3]
    np.testing.assert_array_equal(pred["y"], ds.sales[pred["row"], pred["d"] - 1])

    md = run_error_analysis(cfg, ds)
    assert md == reports / "error_analysis.md" and md.exists()
    text = md.read_text(encoding="utf-8")
    for section in ["By category", "Fast vs slow sellers", "Event days vs normal days",
                    "Short vs established history", "Where it fails"]:
        assert section in text
    tab = pd.read_csv(reports / "error_analysis.csv")
    assert {"category", "velocity", "day_type", "history"} <= set(tab["segment_type"])
    assert {"lgbm_wape", "snaive_wape", "lgbm_coverage"} <= set(tab.columns)


def test_evaluate_window_baselines_only(ds):
    origin = ds.last_day - 28
    res = evaluate_window(None, ds, origin)
    assert set(res.metrics) == {"snaive", "ma28"}
    assert list(res.predictions.columns) == PRED_COLS
    assert res.predictions["point"].isna().all()
    assert len(res.predictions) == ds.n_series * 28
    with pytest.raises(ValueError):
        evaluate_window(None, ds, ds.last_day - 27)


def test_evaluate_window_perfect_snaive_is_zero(ds):
    """If the future repeats last week exactly, seasonal naive scores 0."""
    from dataclasses import replace
    origin = ds.last_day - 28
    sales = ds.sales.copy()
    sales[:, origin:] = np.tile(sales[:, origin - 7:origin], 4)
    res = evaluate_window(None, replace(ds, sales=sales), origin)
    assert res.metrics["snaive"]["wrmsse"] == 0.0
    assert res.metrics["snaive"]["wape"] == 0.0
