"""Integration hooks of the v2 ML layer: features, ForecastModel, pipeline, CLI."""
import json

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import func, select

from retail_forecast import cli, db
from retail_forecast.data.store import load_dataset, load_state
from retail_forecast.features.build import FeatureSpec, training_rows
from retail_forecast.ml.anomaly import AnomalyDetector, load_exclusions
from retail_forecast.ml.stockout import StockoutClassifier
from retail_forecast.models.lgbm import ForecastModel
from retail_forecast.models.registry import Registry
from retail_forecast.pipeline import ml_hooks
from retail_forecast.pipeline.bootstrap import bootstrap
from retail_forecast.pipeline.daily import tick
from retail_forecast.pipeline.retrain import retrain


def _df(eng, table):
    with eng.connect() as conn:
        return pd.DataFrame(conn.execute(select(table)).fetchall(), columns=[c.name for c in table.columns])


def test_training_rows_exclusions_drop_targets_only(ds):
    spec = FeatureSpec()
    base = training_rows(ds, 600, spec, 200)
    pick = base.iloc[[0, 50, 400]]
    ex = pd.DataFrame({"id": ds.meta["id"].to_numpy()[pick["row"].to_numpy()], "d": pick["d"].to_numpy()})
    ex = pd.concat([ex, pd.DataFrame({"id": ["nope"], "d": [10]})], ignore_index=True)
    out = training_rows(ds, 600, spec, 200, exclude=ex)
    assert len(out) == len(base) - 3
    key = lambda df: set(zip(df["row"], df["d"]))
    assert key(base) - key(out) == set(zip(pick["row"], pick["d"]))
    merged = base.merge(out, on=["row", "d"], suffixes=("", "_x"))
    np.testing.assert_array_equal(merged["lag_28"].to_numpy(), merged["lag_28_x"].to_numpy())


def test_forecast_model_segment_feature_round_trip_and_tuned_params(cfg, ds, tmp_path):
    m = ForecastModel.from_config(cfg)
    assert m.segmentation and m.feature_names[-1] == "segment" and not m.tuned
    m.fit(ds, cutoff=600)
    assert m.segmenter is not None and m.segmenter.fit_window <= 364
    m.save(tmp_path / "m")
    again = ForecastModel.load(tmp_path / "m")
    a, b = m.forecast(ds, 600, 28), again.forecast(ds, 600, 28)
    pd.testing.assert_frame_equal(a, b)

    off = ForecastModel.from_config(cfg)
    off.segmentation = None
    assert "segment" not in off.feature_names

    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    (cfg.paths.reports / "tuning.json").write_text(json.dumps({"best_params": {
        "params": {"num_leaves": 9, "min_data_in_leaf": 30, "learning_rate": 0.07,
                   "feature_fraction": 0.7, "lambda_l2": 1.0},
        "num_boost_round": 25, "tweedie_variance_power": 1.3}}), encoding="utf-8")
    assert ForecastModel.from_config(cfg).params["num_leaves"] == cfg["model"]["params"]["num_leaves"]
    cfg.raw["ml"]["tuning"]["enabled"] = True
    t = ForecastModel.from_config(cfg)
    assert t.tuned and t.params["num_leaves"] == 9 and t.num_boost_round == 25
    assert t.tweedie_variance_power == 1.3 and t.params["max_bin"] == cfg["model"]["params"]["max_bin"]


def test_pipeline_ml_hooks_end_to_end(prepared):
    cfg = prepared
    # Narrow q10-q90 band -> the q90 rule under-orders, so the tiny fixture has stockouts to learn.
    cfg.raw["model"]["calibration"]["target"] = 0.2
    cfg.raw["decision"]["initial_days_of_cover"] = 3
    out = bootstrap(cfg)
    eng = db.get_engine(cfg.database_url)
    assert out["stockout"]["status"] == "trained" and out["anomaly"]["end_day"] == out["day"]
    mv = _df(eng, db.model_versions)
    assert mv["risk_pr_auc"].notna().all() and mv["risk_baseline_pr_auc"].notna().all()
    assert mv["risk_recall_top50"].notna().all() and (~mv["tuned"].astype(bool)).all()
    items = _df(eng, db.items)
    assert items["segment"].notna().all() and items["segment"].nunique() > 1
    rec = _df(eng, db.recommendations)
    assert rec["stockout_prob"].between(0, 1).all() and rec["segment"].notna().all()
    clf = StockoutClassifier.load(ml_hooks.stockout_dir(cfg))
    assert clf.segmenter is not None and ml_hooks.panel_path(cfg).exists()

    # a 50x spike in the next feed file is flagged and excluded from training
    state = load_state(cfg)
    d = state["last_released"] + 1
    f = cfg.paths.holdout / f"d_{d:04d}.csv"
    feed = pd.read_csv(f)
    ds = load_dataset(cfg)
    r = int(np.argmax(ds.sales[:, -28:].mean(axis=1)))
    spike_id = ds.meta["id"].iloc[r]
    feed.loc[feed["id"] == spike_id, "sales"] = 50 * max(int(ds.sales[r, -28:].mean()), 1)
    feed.to_csv(f, index=False)
    res = tick(cfg)
    assert res["processed"] == [d]
    assert res["days"][0]["anomalies"]["items"] >= 1
    an = _df(eng, db.anomalies)
    hit = an[(an["kind"] == "item") & (an["item_id"] == ds.meta["item_id"].iloc[r])
             & (an["store_id"] == ds.meta["store_id"].iloc[r])]
    assert len(hit) == 1 and hit["excluded_from_training"].all()
    ex = load_exclusions(cfg)
    assert ((ex["id"] == spike_id) & (ex["d"] == d)).any()
    rec = _df(eng, db.recommendations)
    latest = rec[rec["run_date"] == rec["run_date"].max()]
    assert latest["stockout_prob"].notna().all()

    # forced retrain: excludes the spike, refreshes classifier (appended panel) and detector
    before = pd.read_parquet(ml_hooks.panel_path(cfg))
    out = retrain(cfg, force=True)
    assert out["excluded_item_days"] >= 1
    assert out["stockout"]["status"] == "trained" and out["stockout"]["chunk_rows"] > 0
    after = pd.read_parquet(ml_hooks.panel_path(cfg))
    assert after["d"].max() > before["d"].max()
    assert AnomalyDetector.load(ml_hooks.anomaly_path(cfg)).end_day == d
    live = Registry(cfg).get(Registry(cfg).live_version())
    assert live["metrics"]["risk_pr_auc"] is not None
    with eng.connect() as conn:
        n_live = conn.execute(select(func.count()).select_from(db.model_versions)
                              .where(db.model_versions.c.is_live)).scalar()
    assert n_live == 1


def test_cli_ml_commands(prepared, monkeypatch, capsys):
    monkeypatch.setenv("RF_STORES", "CA_1,TX_1")
    p = cli.build_parser()
    assert p.parse_args(["anomalies", "--day", "5"]).day == 5
    a = p.parse_args(["stockout", "--stride", "3", "--panel-days", "200", "--holdout"])
    assert (a.stride, a.panel_days, a.holdout) == (3, 200, True)
    a = p.parse_args(["tune", "--trials", "2", "--folds", "1", "--rounds", "10"])
    assert (a.trials, a.folds, a.rounds) == (2, 1, 10)
    for cmd in ["segment", "anomalies", "stockout", "tune"]:
        with pytest.raises(SystemExit):
            cli.main([cmd, "--help"])
    capsys.readouterr()
    assert cli.main(["anomalies", "--day", "650", "--holdout"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["day"] == 650 and out["n_items"] == 40 and len(out["store_days"]) == 2
    assert cli.main(["segment"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out["profile"]) == prepared["ml"]["segmentation"]["n_clusters"]
    assert (prepared.paths.reports / "segments.csv").exists()
