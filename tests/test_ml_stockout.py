import json

import numpy as np
import pandas as pd
import pytest

from retail_forecast.data.dataset import Dataset
from retail_forecast.data.synthetic import make_calendar
from retail_forecast.decision.inventory import Inventory
from retail_forecast.features.build import FeatureSpec
from retail_forecast.ml.segmentation import Segmenter
from retail_forecast.ml.stockout import (FEATURES, StockoutClassifier, build_panel, evaluate,
                                         risk_features, train_and_evaluate)
from retail_forecast.models.lgbm import ForecastModel


class ConstModel:
    """Duck-typed forecast model: constant q-forecasts per series."""

    def __init__(self, q90, cutoff_day):
        self.q90 = np.asarray(q90, dtype=float)
        self.cutoff_day = cutoff_day
        self.spec = FeatureSpec()
        self.calls = []

    def forecast(self, ds, origin, horizon=28, calibrated=True):
        self.calls.append(origin)
        n = len(self.q90)
        days = np.arange(origin + 1, origin + horizon + 1)
        q = np.repeat(self.q90, horizon)
        return pd.DataFrame({"row": np.repeat(np.arange(n), horizon), "d": np.tile(days, n),
                             "y": np.nan, "point": q, "q10": q / 2, "q50": q, "q90": q})


class ScaledModel:
    """Wraps a fitted ForecastModel and under-forecasts, so stockouts are frequent."""

    def __init__(self, model, factor):
        self.m, self.f = model, factor
        self.cutoff_day, self.spec = model.cutoff_day, model.spec

    def forecast(self, ds, origin, horizon=28, calibrated=True):
        out = self.m.forecast(ds, origin, horizon)
        out[["q10", "q50", "q90", "point"]] *= self.f
        return out


def _hand_dataset(T=120):
    cal = make_calendar(T + 28)
    cal["d"] = np.arange(1, len(cal) + 1)
    cal["date"] = pd.to_datetime(cal["date"])
    meta = pd.DataFrame({"id": ["A_CA_1", "B_CA_1", "C_CA_1"], "item_id": ["A", "B", "C"],
                         "dept_id": "D", "cat_id": "FOODS", "store_id": "CA_1", "state_id": "CA"})
    sales = np.stack([np.full(T, 5.0), np.zeros(T), np.ones(T)]).astype(np.float32)
    prices = np.ones((3, len(cal)), dtype=np.float32)
    return Dataset(meta=meta, sales=sales, prices=prices, calendar=cal)


def test_panel_labels_on_hand_built_inventory(cfg):
    ds = _hand_dataset()
    start, end = 50, 100
    model = ConstModel([0.0, 0.0, 2.0], cutoff_day=start)
    panel = build_panel(cfg, ds, start, end, model, None)
    H = cfg["ml"]["stockout"]["horizon_days"]
    assert panel["d"].min() == start and panel["d"].max() == end - H
    p = panel.set_index(["row", "d"])
    # A: 5/day, never reordered (q90 = 0): stock ceil(14*5) = 70 is sold out on day start+14
    a = p.loc[0, "label"]
    np.testing.assert_array_equal(a.index[a == 1], np.arange(start + 7, end - H + 1))
    assert p.loc[(0, start), "on_hand"] == 70 and p.loc[(0, start + 3), "on_hand"] == 55
    # B: no demand -> never a stockout; C: covered by orders -> never a stockout
    assert p.loc[1, "label"].sum() == 0 and p.loc[2, "label"].sum() == 0
    # C ordered at start: ceil(2 * (L+R) - 14) = 6 units, arriving at start + L
    assert p.loc[(2, start), "on_order"] == 6 and p.loc[(2, start), "arriving_7"] == 6
    assert p.loc[(2, start + 3), "on_order"] == 0
    assert p.loc[(2, start), "q90_7"] == pytest.approx(14.0)
    assert set(FEATURES) <= set(panel.columns)
    # forecasts are reused: one call per block of days, not per day
    assert len(model.calls) < (end - start) / 10
    with pytest.raises(ValueError):
        build_panel(cfg, ds, start, end, ConstModel([1, 1, 1], cutoff_day=start + 1))


def test_panel_forecasts_equal_fresh_forecasts(cfg, ds_full):
    model = ForecastModel.from_config(cfg).fit(ds_full, cutoff=560)
    panel = build_panel(cfg, ds_full, 560, 640, model, stride=3)
    assert set(np.diff(np.sort(panel["d"].unique()))) == {3}
    for t in [563, 584, 605]:                           # not forecast origins
        fc = model.forecast(ds_full, origin=t, horizon=7)
        q90 = ForecastModel.to_matrix(fc, "q90", ds_full.n_series).sum(axis=1)
        q50 = ForecastModel.to_matrix(fc, "q50", ds_full.n_series).sum(axis=1)
        row = panel[panel["d"] == t].sort_values("row")
        np.testing.assert_allclose(row["q90_7"], q90, rtol=1e-5, atol=1e-4)
        np.testing.assert_allclose(row["q50_7"], q50, rtol=1e-5, atol=1e-4)


def test_train_and_evaluate_time_folds_metrics_and_round_trip(cfg, ds_full, tmp_path):
    cfg.raw["ml"]["stockout"]["num_boost_round"] = 40
    base = ForecastModel.from_config(cfg).fit(ds_full, cutoff=400)
    model = ScaledModel(base, 0.6)
    seg = Segmenter.from_config(cfg).fit(ds_full.sales[:, :400])
    clf, res = train_and_evaluate(cfg, ds_full, 700, model=model, segmenter=seg, panel_days=300)
    assert res["positive_rate"] > 0.01
    for name in ["lgbm", "logreg", "rule"]:
        for key in ["precision", "recall", "pr_auc", "recall_top50"]:
            v = res["mean"][name][key]
            assert v is not None and 0 <= v <= 1, (name, key)
    for f in res["folds"]:
        assert f["train_label_max_day"] < f["test_days"][0]       # never trains on later days
        assert f["train_days"][1] < f["test_days"][0]
        assert {"lgbm", "logreg", "rule"} == set(f["metrics"])
    starts = [f["test_days"][0] for f in res["folds"]]
    assert starts == sorted(starts) and res["folds"][-1]["test_days"][1] == 700 - 7
    saved = json.loads((cfg.paths.reports / "stockout.json").read_text(encoding="utf-8"))
    assert saved["mean"]["lgbm"]["pr_auc"] == pytest.approx(res["mean"]["lgbm"]["pr_auc"])
    assert "panel" in saved["timings"]

    # save / load round trip; live features for "today"
    again = StockoutClassifier.load(cfg.paths.artifacts / "stockout")
    assert again.threshold == clf.threshold and again.segmenter.labels == seg.labels
    day = 650
    inv = Inventory.initial(ds_full.sales[:, :day], 3)
    fc = base.forecast(ds_full, origin=day, horizon=28)
    feats = risk_features(cfg, ds_full, day, inv, fc, again.segmenter, review_anchor=643)
    assert list(feats.columns[:3]) == ["d", "row", "store_id"] and set(FEATURES) <= set(feats.columns)
    assert (feats["days_to_review"] == 7 - (day - 643) % 7).all()
    q90 = ForecastModel.to_matrix(fc, "q90", ds_full.n_series)
    np.testing.assert_allclose(feats["q90_7"], q90[:, :7].sum(axis=1), rtol=1e-5)
    np.testing.assert_array_equal(feats["rule_flag"] > 0, inv.on_hand < q90[:, :3].sum(axis=1))
    np.testing.assert_allclose(clf.predict_proba(feats), again.predict_proba(feats))
    np.testing.assert_allclose(clf.baseline_proba(feats), again.baseline_proba(feats))


def test_evaluate_rejects_too_short_panel(cfg):
    ds = _hand_dataset()
    panel = build_panel(cfg, ds, 50, 100, ConstModel([0.0, 0.0, 2.0], cutoff_day=50))
    with pytest.raises(ValueError):
        evaluate(cfg, panel, folds=3, write=False)
