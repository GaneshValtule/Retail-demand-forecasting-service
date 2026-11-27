import json

import pandas as pd
import pytest
from sqlalchemy import func, select

from retail_forecast import db
from retail_forecast.data.store import load_state, save_state
from retail_forecast.models.registry import Registry
from retail_forecast.pipeline.bootstrap import bootstrap
from retail_forecast.pipeline.common import load_inventory
from retail_forecast.pipeline.daily import run_daily, tick
from retail_forecast.pipeline.retrain import promotion_decision, retrain


def _count(eng, table, *where):
    with eng.connect() as conn:
        return conn.execute(select(func.count()).select_from(table).where(*where)).scalar()


def _df(eng, table):
    with eng.connect() as conn:
        return pd.DataFrame(conn.execute(select(table)).fetchall(), columns=[c.name for c in table.columns])


@pytest.fixture
def live(prepared):
    out = bootstrap(prepared)
    return prepared, out


# -- promotion rule ------------------------------------------------------------------
@pytest.mark.parametrize("cand,live_,cov,expected", [
    (0.98, 1.00, 0.80, True),     # 2% better, coverage in band
    (0.99, 1.00, 0.80, True),     # exactly 1% better
    (0.995, 1.00, 0.80, False),   # only 0.5% better
    (1.05, 1.00, 0.80, False),    # worse
    (0.90, 1.00, 0.70, False),    # better but coverage too low
    (0.90, 1.00, 0.90, False),    # better but coverage too high
    (0.90, 1.00, 0.75, True),     # band edges inclusive
    (0.90, 1.00, 0.85, True),
    (0.90, None, 0.50, True),     # no live model: promote
    (float("nan"), 1.0, 0.8, False),
])
def test_promotion_decision(cand, live_, cov, expected):
    ok, reason = promotion_decision(cand, live_, cov, min_improvement=0.01,
                                    coverage_low=0.75, coverage_high=0.85)
    assert ok is expected
    assert reason.startswith("promoted" if expected else "not promoted")
    if live_ is not None and cand == cand:
        assert f"{cand:.4f}" in reason and f"{live_:.4f}" in reason and f"{cov:.3f}" in reason


# -- bootstrap / daily -----------------------------------------------------------------
def test_bootstrap_populates_tables(live):
    cfg, out = live
    eng = db.get_engine(cfg.database_url)
    n = out["n_series"]
    assert n == 40
    for t in (db.items, db.actuals, db.store_actuals, db.forecasts, db.recommendations,
              db.model_versions, db.drift, db.pipeline_runs):
        assert _count(eng, t) > 0, t.name
    assert _count(eng, db.items) == n
    assert _count(eng, db.forecasts) == n * 28
    assert _count(eng, db.recommendations) == n
    mv = _df(eng, db.model_versions)
    assert mv["is_live"].sum() == 1 and mv.loc[mv["is_live"], "version"].item() == out["version"]
    assert mv["wrmsse"].notna().all() and mv["baseline_wrmsse"].notna().all()
    assert Registry(cfg).live_version() == out["version"]
    state = load_state(cfg)
    # live model fitted to T, its backtest twin (used for fair comparisons) to T-28
    reg = Registry(cfg)
    assert reg.get(out["version"])["cutoff_day"] == state["history_end"]
    twin = json.loads((reg.root / out["version"] / "backtest_model" / "model.json").read_text())
    assert twin["cutoff_day"] == state["history_end"] - 28
    assert state["last_processed"] == state["history_end"] == state["inventory_start_day"]
    assert state["last_retrain_day"] == state["history_end"]
    inv, day = load_inventory(cfg)
    assert day == state["history_end"] and inv.n_series == n
    rec = _df(eng, db.recommendations)
    assert rec["is_review_day"].all()                       # start day is a review day
    assert (inv.on_order == rec["order_qty"].to_numpy()).all()  # orders placed
    assert _df(eng, db.pipeline_runs)["status"].tolist() == ["ok"]


def test_tick_processes_one_day(live):
    cfg, _ = live
    eng = db.get_engine(cfg.database_url)
    before = load_state(cfg)
    out = tick(cfg)
    state = load_state(cfg)
    d = before["last_processed"] + 1
    assert out["released"] == d and out["processed"] == [d]
    assert state["last_processed"] == state["last_ingested"] == d
    err = _df(eng, db.daily_error)
    assert len(err) == 2 and set(err["store_id"]) == {"CA_1", "TX_1"}   # one row per store
    assert (err["n"] == 20).all() and (err["n_covered"] <= err["n"]).all()
    mon = _df(eng, db.monitoring)
    assert len(mon) == 1 and mon["wape_7d"].notna().all() and mon["coverage_28d"].between(0, 1).all()
    fc = _df(eng, db.forecasts)
    assert fc["run_date"].nunique() == 2
    rec = _df(eng, db.recommendations)
    assert rec["run_date"].nunique() == 2
    assert not rec.loc[rec["run_date"] == rec["run_date"].max(), "is_review_day"].any()
    assert _count(eng, db.drift) == 4
    assert load_inventory(cfg)[1] == d

    # nothing new -> noop, and re-processing a day after a "crash" is harmless
    assert run_daily(cfg)["processed"] == []
    state["last_processed"] = d - 1
    save_state(cfg, state)
    assert run_daily(cfg)["processed"] == [d]
    assert _count(eng, db.forecasts) == 2 * 40 * 28
    assert load_state(cfg)["last_processed"] == d
    runs = _df(eng, db.pipeline_runs)
    assert runs["status"].tolist() == ["ok", "ok", "noop", "ok"]


def test_corrupted_feed_is_rejected_and_logged(live):
    cfg, _ = live
    eng = db.get_engine(cfg.database_url)
    before = load_state(cfg)
    d = before["last_released"] + 1
    f = cfg.paths.holdout / f"d_{d:04d}.csv"
    feed = pd.read_csv(f)
    feed.loc[0, "sales"] = -3
    feed.to_csv(f, index=False)
    out = tick(cfg)
    assert out["processed"] == [] and len(out["rejected"]) == 1
    state = load_state(cfg)
    assert state["last_ingested"] == state["last_processed"] == before["last_processed"]
    dq = _df(eng, db.data_quality)
    assert len(dq) == 1 and not dq["ok"].item() and "negative" in dq["errors"].item()
    assert (cfg.paths.rejected / f.name).exists()
    assert not (cfg.paths.sales_dir / f"d_{d:04d}.parquet").exists()
    assert _df(eng, db.pipeline_runs)["status"].iloc[-1] == "warning"


def test_retrain_logs_promotion_decision(live):
    cfg, boot = live
    eng = db.get_engine(cfg.database_url)
    assert retrain(cfg)["status"] == "skipped"            # not due right after bootstrap
    assert _count(eng, db.promotions) == 0
    out = retrain(cfg, force=True)
    assert out["status"] in ("promoted", "kept")
    promos = _df(eng, db.promotions)
    assert len(promos) == 1
    p = promos.iloc[0]
    assert p["live_version"] == boot["version"]
    assert "WRMSSE" in p["reason"] and "coverage" in p["reason"]
    T = load_state(cfg)["history_end"]
    assert f"backtest twin of {boot['version']} (cut-off d_{T - 28})" in p["reason"]
    assert p["candidate_wrmsse"] > 0 and p["live_wrmsse"] > 0
    # the rule recorded is the rule applied
    expect, _ = promotion_decision(p["candidate_wrmsse"], p["live_wrmsse"], p["candidate_coverage"])
    assert bool(p["promoted"]) == expect
    mv = _df(eng, db.model_versions)
    assert mv["is_live"].sum() == 1
    assert mv.loc[mv["is_live"], "version"].item() == Registry(cfg).live_version()
    assert len(mv) == (2 if p["promoted"] else 1)


def test_tick_retrains_when_due_and_prunes(live):
    cfg, _ = live
    cfg.raw["mlops"]["retrain_every_days"] = 1
    eng = db.get_engine(cfg.database_url)
    out = tick(cfg)
    d = out["processed"][0]
    assert [r["day"] for r in out["retrain"]] == [d]
    assert load_state(cfg)["last_retrain_day"] == d
    assert _count(eng, db.promotions) == 1
    fc = _df(eng, db.forecasts)
    latest = fc[fc["run_date"] == fc["run_date"].max()]
    assert latest["model_version"].unique().tolist() == [Registry(cfg).live_version()]

    # prune: forecasts keep the last 8 runs, actuals the last db_history_days
    cfg.raw["mlops"]["retrain_every_days"] = 1000
    cfg.raw["mlops"]["db_history_days"] = 20
    for _ in range(8):
        tick(cfg)
    fc = _df(eng, db.forecasts)
    assert fc["run_date"].nunique() == 8
    assert pd.to_datetime(_df(eng, db.actuals)["date"]).nunique() == 21
    assert json.loads(cfg.paths.state_file.read_text())["last_processed"] == d + 8
