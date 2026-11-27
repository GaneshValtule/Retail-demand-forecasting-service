import json

import numpy as np
import pandas as pd
import pytest

from retail_forecast.decision.inventory import Inventory
from retail_forecast.decision.simulate import run_policy, simulate


def _poisson_demand(n=30, days=200, seed=1):
    rng = np.random.default_rng(seed)
    lam = rng.uniform(0.2, 5.0, size=(n, 1))
    return rng.poisson(lam, size=(n, days)).astype(np.float32)


def test_perfect_foresight_has_no_stockouts():
    L, R = 3, 7
    sales = _poisson_demand()
    start, n_days = 100, 90

    def oracle(t):  # q90 = the actual demand of days t+1 .. t+L+R
        return sales[:, t:t + L + R]

    # Start with just enough stock to bridge the first lead time; the oracle rule
    # must then never run out.
    inv = Inventory(on_hand=sales[:, start:start + L].sum(axis=1))
    out = run_policy(sales, start, n_days, inv, oracle, L, R)
    m = out["metrics"]
    assert m["stockout_days"] == 0
    assert m["service_level"] == pytest.approx(1.0)
    assert m["lost_units"] == 0


def test_run_policy_accounting():
    L, R = 3, 7
    sales = _poisson_demand(seed=2)
    start, n_days = 100, 50
    under = run_policy(sales, start, n_days, Inventory.initial(sales[:, :start], 2),
                       lambda t: 0.3 * sales[:, t:t + L + R], L, R)
    m, d = under["metrics"], under["daily"]
    assert m["stockout_days"] > 0
    assert m["met_units"] + m["lost_units"] == pytest.approx(m["demand_units"])
    assert m["demand_units"] == pytest.approx(sales[:, start:start + n_days].sum())
    assert len(d["on_hand"]) == n_days and (d["on_hand"] >= 0).all()
    # stock flow: start + ordered-and-arrived - sold = end stock
    start_stock = Inventory.initial(sales[:, :start], 2).on_hand.sum()
    assert d["on_hand"][-1] <= start_stock + m["units_ordered"] - m["met_units"] + 1e-6


def test_simulate_on_fixture(prepared, ds_full):
    cfg = prepared
    start = ds_full.last_day - 60
    res = simulate(cfg, ds_full, start_day=start, n_days=21)

    for k in ("lead_time_days", "review_days", "initial_days_of_cover", "demand"):
        assert k in res["assumptions"]
    for run in ("lgbm", "baseline"):
        m = res[run]
        for k in ("stockout_days", "service_level", "avg_inventory_units",
                  "avg_inventory_per_item", "units_ordered", "lost_units"):
            assert k in m
        assert 0.0 <= m["service_level"] <= 1.0
        assert m["avg_inventory_per_item"] == pytest.approx(m["avg_inventory_units"] / ds_full.n_series)
        assert m["met_units"] + m["lost_units"] == pytest.approx(m["demand_units"])
    # same days, same demand in both runs
    assert res["lgbm"]["demand_units"] == res["baseline"]["demand_units"]
    assert res["lgbm"]["demand_units"] == pytest.approx(ds_full.sales[:, start:start + 21].sum())
    bl, lg = res["baseline"], res["lgbm"]
    if bl["stockout_days"]:
        assert res["stockout_reduction_pct"] == pytest.approx(
            100 * (bl["stockout_days"] - lg["stockout_days"]) / bl["stockout_days"], abs=0.01)
    assert res["inventory_change_pct"] == pytest.approx(
        100 * (lg["avg_inventory_units"] - bl["avg_inventory_units"]) / bl["avg_inventory_units"], abs=0.01)

    rep = cfg.paths.reports
    saved = json.loads((rep / "simulation.json").read_text())
    assert saved["lgbm"]["stockout_days"] == lg["stockout_days"]
    daily = pd.read_csv(rep / "simulation_daily.csv")
    assert list(daily.columns) == ["day", "date", "run", "stockouts", "demand", "met", "on_hand"]
    assert len(daily) == 2 * 21
    assert daily["day"].min() == start + 1 and daily["day"].max() == start + 21
    for run in ("lgbm", "baseline"):
        part = daily[daily["run"] == run]
        assert part["stockouts"].sum() == res[run]["stockout_days"]
        assert part["on_hand"].mean() == pytest.approx(res[run]["avg_inventory_units"])


def test_simulate_rejects_model_trained_after_start(prepared, ds_full):
    from retail_forecast.models.lgbm import ForecastModel

    start = ds_full.last_day - 30
    model = ForecastModel.from_config(prepared)
    model.cutoff_day = start + 1
    with pytest.raises(ValueError):
        simulate(prepared, ds_full, start_day=start, n_days=10, model=model)


def test_simulate_with_retraining(prepared, ds_full):
    prepared.raw["decision"]["sim_retrain_every"] = 7
    start = ds_full.last_day - 30
    res = simulate(prepared, ds_full, start_day=start, n_days=15)
    # reviews at start, start+7, start+14 -> refits at start+7 and start+14
    assert res["model"]["retrains"] == 2
    assert res["assumptions"]["lgbm_retrain_every_days"] == 7


def test_interp_helper():
    from retail_forecast.decision.simulate import _interp
    assert _interp(15.0, [30, 10, 20], [3, 1, 2]) == pytest.approx(1.5)   # unsorted input
    assert _interp(5.0, [10, 20], [1, 2]) is None                        # outside the range


def test_frontier_matches_default_run_and_is_monotone(prepared, ds_full):
    from retail_forecast.decision.simulate import frontier
    from retail_forecast.models.lgbm import ForecastModel
    cfg = prepared
    start = ds_full.last_day - 60
    model = ForecastModel.from_config(cfg).fit(ds_full.truncate(start))
    base = simulate(cfg, ds_full, start_day=start, n_days=28, model=model)
    res = frontier(cfg, ds_full, start_day=start, n_days=28, model=model,
                   multipliers=[0.5, 1.5, 3.0])
    pts = pd.DataFrame(res["points"])
    assert sorted(pts["multiplier"].unique()) == [0.5, 1.0, 1.5, 3.0]     # m = 1 always added
    for run in ("lgbm", "baseline"):
        p = pts[pts["run"] == run].sort_values("multiplier")
        m1 = p[p["multiplier"] == 1.0].iloc[0]
        # m = 1 reproduces the default simulation exactly (same cached forecasts, same rule)
        assert m1["stockout_days"] == base[run]["stockout_days"]
        assert m1["avg_inventory_units"] == pytest.approx(base[run]["avg_inventory_units"])
        # more safety stock -> more inventory, never more stockout days
        assert (np.diff(p["avg_inventory_units"].to_numpy()) >= 0).all()
        assert (np.diff(p["stockout_days"].to_numpy()) <= 0).all()
    a = res["comparisons"]["at_baseline_default"]
    assert a["inventory_units"] == pytest.approx(base["baseline"]["avg_inventory_units"])
    # the baseline evaluated at its own default point gives back its own numbers
    assert a["stockout_days_at_equal_inventory"]["baseline"] == pytest.approx(
        base["baseline"]["stockout_days"])
    assert a["inventory_for_equal_stockouts"]["baseline"] is None or \
        a["inventory_for_equal_stockouts"]["baseline"] > 0
    rep = cfg.paths.reports
    assert json.loads((rep / "simulation_frontier.json").read_text())["multipliers"] == [0.5, 1.0, 1.5, 3.0]
    assert len(pd.read_csv(rep / "simulation_frontier.csv")) == 8
