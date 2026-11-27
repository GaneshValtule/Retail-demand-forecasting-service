"""Replay held-back days with the reorder rule: LightGBM q90 vs seasonal-naive q90.

Both runs use the same days, the same starting stock and the same rule; only
the q90 forecast that feeds the rule differs.

Day ``t`` of the replay (``start_day < t <= start_day + n_days``):
receive orders due at ``t`` -> sell ``min(stock, demand_t)`` -> if ``t`` is a
review day, forecast ``t+1 .. t+L+R`` from data up to ``t`` and place an order
that arrives at the start of ``t + L``. The first review is at the end of
``start_day`` itself, before any replayed day.

Demand is the observed sales of the day. M5 sales are censored demand (a
product that was out of stock in reality shows 0 sales), so true lost sales are
under-counted for both runs alike.
"""
from __future__ import annotations

import json
import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.dataset import Dataset
from ..models.baselines import seasonal_naive_interval
from ..models.lgbm import ForecastModel
from ..models.tracking import start_run
from .inventory import Inventory
from .reorder import reorder_quantity

log = logging.getLogger(__name__)

RUNS = ("lgbm", "baseline")


def run_policy(actual: np.ndarray, start_day: int, n_days: int, inventory: Inventory,
               q90_at: Callable[[int], np.ndarray], lead_time: int, review: int) -> dict:
    """Replay days ``start_day+1 .. start_day+n_days`` for one forecast source.

    ``actual`` is the [N, >= start_day+n_days] demand matrix (column ``d-1`` =
    day ``d``); ``q90_at(t)`` returns the [N, >= L+R] q90 forecast for days
    ``t+1..`` made at the end of day ``t``. ``inventory`` is modified in place.
    Returns per-day totals and run metrics.
    """
    end = start_day + n_days
    if actual.shape[1] < end:
        raise ValueError(f"actuals end at d_{actual.shape[1]}, simulation needs d_{end}")
    n = actual.shape[0]
    daily = {k: np.zeros(n_days) for k in ("stockouts", "demand", "met", "lost", "on_hand", "ordered")}
    units_ordered = 0.0

    def review_at(t: int) -> float:
        qty = reorder_quantity(q90_at(t), inventory.on_hand, inventory.on_order, lead_time, review)
        inventory.place(t, qty, lead_time)
        return float(qty.sum())

    # Review at the end of start_day; later reviews every R days. A review on the
    # last day is skipped: its order could never arrive inside the window.
    units_ordered += review_at(start_day)
    first_order = units_ordered
    for i, t in enumerate(range(start_day + 1, end + 1)):
        inventory.receive(t)
        s = inventory.consume(actual[:, t - 1])
        daily["stockouts"][i] = s.n_stockouts
        daily["demand"][i] = s.demand.sum()
        daily["met"][i] = s.met.sum()
        daily["lost"][i] = s.lost.sum()
        daily["on_hand"][i] = s.on_hand_end.sum()
        if (t - start_day) % review == 0 and t < end:
            q = review_at(t)
            daily["ordered"][i] = q
            units_ordered += q

    demand = daily["demand"].sum()
    avg_inv = float(daily["on_hand"].mean()) if n_days else 0.0
    metrics = {
        "stockout_days": int(daily["stockouts"].sum()),
        "service_level": float(daily["met"].sum() / demand) if demand > 0 else 1.0,
        "avg_inventory_units": avg_inv,
        "avg_inventory_per_item": avg_inv / n if n else 0.0,
        "units_ordered": float(units_ordered),
        "lost_units": float(daily["lost"].sum()),
        "demand_units": float(demand),
        "met_units": float(daily["met"].sum()),
        "first_order_units": float(first_order),
    }
    return {"metrics": metrics, "daily": daily}


def _pct_change(new: float, old: float) -> float | None:
    if old == 0:
        return None if new != 0 else 0.0
    return round(100.0 * (new - old) / old, 2)


def simulate(cfg, ds_full: Dataset, start_day: int | None = None, n_days: int | None = None,
             model: ForecastModel | None = None) -> dict:
    """Run the LightGBM and baseline replays and write the simulation reports."""
    t0 = time.time()
    dcfg = cfg["decision"]
    L = int(dcfg["lead_time_days"])
    R = int(dcfg["review_days"])
    cover = float(dcfg["initial_days_of_cover"])
    retrain_every = int(dcfg.get("sim_retrain_every") or 0)
    if R < 1 or L < 0:
        raise ValueError("review_days must be >= 1 and lead_time_days >= 0")
    if n_days is None:
        n_days = int(cfg["data"]["holdout_days"])
    if start_day is None:
        start_day = ds_full.last_day - n_days
    start_day, n_days = int(start_day), int(n_days)
    end = start_day + n_days
    if n_days < 1 or start_day < 28 or end > ds_full.last_day:
        raise ValueError(f"cannot simulate d_{start_day + 1}..d_{end}; data ends at d_{ds_full.last_day}")
    H = L + R
    n = ds_full.n_series
    actual = ds_full.sales

    # LightGBM model trained on data up to start_day only.
    if model is None:
        model = ForecastModel.from_config(cfg).fit(ds_full.truncate(start_day))
    elif model.cutoff_day is not None and model.cutoff_day > start_day:
        raise ValueError(f"model cutoff d_{model.cutoff_day} is after simulation start d_{start_day}")
    if H > model.spec.min_lag:
        raise ValueError(f"lead_time + review = {H} exceeds the model's min_lag {model.spec.min_lag}")
    state = {"model": model, "retrains": 0}

    def lgbm_q90(t: int) -> np.ndarray:
        if retrain_every > 0 and t > start_day and (t - start_day) % retrain_every == 0 \
                and state["model"].cutoff_day != t:
            state["model"] = ForecastModel.from_config(cfg).fit(ds_full.truncate(t))
            state["retrains"] += 1
        pred = state["model"].forecast(ds_full, origin=t, horizon=H)  # uses ds_full.truncate(t)
        return np.nan_to_num(ForecastModel.to_matrix(pred, "q90", n), nan=0.0)

    def baseline_q90(t: int) -> np.ndarray:
        return seasonal_naive_interval(actual[:, :t], H)[2]

    inv0 = Inventory.initial(actual[:, :start_day], cover)
    runs = {
        "lgbm": run_policy(actual, start_day, n_days, Inventory.from_dict(inv0.to_dict()),
                           lgbm_q90, L, R),
        "baseline": run_policy(actual, start_day, n_days, Inventory.from_dict(inv0.to_dict()),
                               baseline_q90, L, R),
    }
    lg, bl = runs["lgbm"]["metrics"], runs["baseline"]["metrics"]
    dates = pd.to_datetime(ds_full.date_of(np.arange(start_day + 1, end + 1)))

    result = {
        "assumptions": {
            "lead_time_days": L,
            "review_days": R,
            "initial_days_of_cover": cover,
            "initial_stock_units": float(inv0.on_hand.sum()),
            "initial_stock_rule": "ceil(initial_days_of_cover * mean daily sales of the 28 days "
                                  "up to start_day), per product",
            "demand": "demand = observed daily sales (M5 sales are censored demand, so lost "
                      "sales are under-counted equally in both runs)",
            "unmet_demand": "lost, not backordered",
            "order_timing": "order placed at end of review day t arrives at start of day t+L",
            "review_schedule": "end of start_day, then every review_days days",
            "reorder_rule": "max(0, ceil(sum q90 over next L+R days - on_hand - on_order))",
            "lgbm_retrain_every_days": retrain_every,
        },
        "period": {
            "start_day": start_day + 1, "end_day": end, "n_days": n_days,
            "start_date": dates[0].strftime("%Y-%m-%d"), "end_date": dates[-1].strftime("%Y-%m-%d"),
            "n_items": n,
        },
        "model": {"cutoff_day": model.cutoff_day, "retrains": state["retrains"]},
        "lgbm": lg,
        "baseline": bl,
        # positive = LightGBM has fewer stockout days than the baseline
        "stockout_reduction_pct": (None if bl["stockout_days"] == 0 else
                                   round(100.0 * (bl["stockout_days"] - lg["stockout_days"])
                                         / bl["stockout_days"], 2)),
        # positive = LightGBM holds more stock than the baseline
        "inventory_change_pct": _pct_change(lg["avg_inventory_units"], bl["avg_inventory_units"]),
        "service_level_change": round(lg["service_level"] - bl["service_level"], 6),
        "seconds": None,
    }
    result["seconds"] = round(time.time() - t0, 2)

    rows = []
    for name in RUNS:
        d = runs[name]["daily"]
        rows.append(pd.DataFrame({
            "day": np.arange(start_day + 1, end + 1), "date": dates.strftime("%Y-%m-%d"), "run": name,
            "stockouts": d["stockouts"].astype(int), "demand": d["demand"], "met": d["met"],
            "on_hand": d["on_hand"],
        }))
    daily_df = pd.concat(rows, ignore_index=True)

    reports = cfg.paths.reports
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "simulation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    daily_df.to_csv(reports / "simulation_daily.csv", index=False)
    log.info("simulation d_%d..d_%d: stockout days lgbm=%d baseline=%d, avg inventory %.0f vs %.0f",
             start_day + 1, end, lg["stockout_days"], bl["stockout_days"],
             lg["avg_inventory_units"], bl["avg_inventory_units"])

    with start_run(cfg, "simulation") as run:
        run.log_params({"lead_time_days": L, "review_days": R, "initial_days_of_cover": cover,
                        "start_day": start_day, "n_days": n_days, "n_items": n,
                        "sim_retrain_every": retrain_every, "model_cutoff_day": model.cutoff_day})
        metrics = {f"{r}_{k}": v for r in RUNS for k, v in result[r].items()}
        metrics.update({k: result[k] for k in
                        ("stockout_reduction_pct", "inventory_change_pct", "service_level_change")})
        run.log_metrics(metrics)
        if run.run_id is not None:
            with tempfile.TemporaryDirectory() as tmp:
                for f in ("simulation.json", "simulation_daily.csv"):
                    shutil.copy(reports / f, Path(tmp) / f)
                run.log_artifacts(Path(tmp), "simulation")
    return result


# -- like-for-like comparison: stockout days vs inventory frontier -------------------------

DEFAULT_MULTIPLIERS = (0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)


def _interp(target: float, xs, ys) -> float | None:
    """Linear interpolation of ``ys`` at ``target``; None outside the traced range of ``xs``."""
    xs, ys = np.asarray(xs, dtype=float), np.asarray(ys, dtype=float)
    order = np.argsort(xs, kind="stable")
    xs, ys = xs[order], ys[order]
    if not len(xs) or target < xs[0] or target > xs[-1]:
        return None
    return float(np.interp(target, xs, ys))


def frontier(cfg, ds_full: Dataset, start_day: int | None = None, n_days: int | None = None,
             model: ForecastModel | None = None, multipliers=None) -> dict:
    """Trace stockout days against average inventory for both forecast sources.

    The default simulation compares two policies that hold different amounts of stock (the
    seasonal-naive q90 is wider), so it mixes forecast quality with a service/cost choice.
    Here the order-up-to level of the same rule is scaled by a safety multiplier ``m``
    (order = max(0, ceil(m * sum q90[L+R] - on_hand - on_order))) for BOTH sources, which
    traces each policy's stockout-days vs inventory curve. Forecasts do not depend on the
    inventory, so each source's q90 is computed once per review day and reused for every m.

    Reports (a) stockout days of both at the baseline's default inventory (m = 1) and
    (b) the inventory each needs to reach the baseline's default stockout days, plus the
    mirror comparisons at LightGBM's default point. Writes ``reports/simulation_frontier.json``
    and ``.csv``. One LightGBM model fitted at ``start_day`` (``sim_retrain_every`` is ignored).
    """
    t0 = time.time()
    dcfg = cfg["decision"]
    L, R = int(dcfg["lead_time_days"]), int(dcfg["review_days"])
    cover = float(dcfg["initial_days_of_cover"])
    mults = sorted({float(m) for m in (multipliers or DEFAULT_MULTIPLIERS)} | {1.0})
    if min(mults) <= 0:
        raise ValueError("multipliers must be > 0")
    if n_days is None:
        n_days = int(cfg["data"]["holdout_days"])
    if start_day is None:
        start_day = ds_full.last_day - n_days
    start_day, n_days = int(start_day), int(n_days)
    end = start_day + n_days
    if n_days < 1 or start_day < 28 or end > ds_full.last_day:
        raise ValueError(f"cannot simulate d_{start_day + 1}..d_{end}; data ends at d_{ds_full.last_day}")
    H, n, actual = L + R, ds_full.n_series, ds_full.sales
    if model is None:
        model = ForecastModel.from_config(cfg).fit(ds_full.truncate(start_day))
    elif model.cutoff_day is not None and model.cutoff_day > start_day:
        raise ValueError(f"model cutoff d_{model.cutoff_day} is after simulation start d_{start_day}")

    review_days = [start_day] + [t for t in range(start_day + 1, end) if (t - start_day) % R == 0]
    t1 = time.time()
    cache = {
        "lgbm": {t: np.nan_to_num(ForecastModel.to_matrix(
            model.forecast(ds_full, origin=t, horizon=H), "q90", n), nan=0.0) for t in review_days},
        "baseline": {t: seasonal_naive_interval(actual[:, :t], H)[2] for t in review_days},
    }
    forecast_seconds = round(time.time() - t1, 2)
    inv0 = Inventory.initial(actual[:, :start_day], cover)

    points = []
    for name in RUNS:
        for m in mults:
            res = run_policy(actual, start_day, n_days, Inventory.from_dict(inv0.to_dict()),
                             lambda t, _c=cache[name], _m=m: _m * _c[t], L, R)["metrics"]
            points.append({"run": name, "multiplier": m, **res})
    df = pd.DataFrame(points)

    def curve(name):
        c = df[df["run"] == name]
        return c["avg_inventory_units"].to_numpy(), c["stockout_days"].to_numpy()

    def default(name) -> dict:
        return df[(df["run"] == name) & (df["multiplier"] == 1.0)].iloc[0].to_dict()

    comparisons = {}
    for ref in RUNS:  # anchor on each policy's default point
        d = default(ref)
        at_inv = {r: _interp(d["avg_inventory_units"], *curve(r)) for r in RUNS}
        inv_needed = {r: _interp(d["stockout_days"], curve(r)[1], curve(r)[0]) for r in RUNS}
        lg, bl = at_inv["lgbm"], at_inv["baseline"]
        li, bi = inv_needed["lgbm"], inv_needed["baseline"]
        comparisons[f"at_{ref}_default"] = {
            "inventory_units": d["avg_inventory_units"], "stockout_days": d["stockout_days"],
            # (a) equal inventory: stockout days of each policy
            "stockout_days_at_equal_inventory": at_inv,
            "lgbm_stockout_reduction_pct": (None if lg is None or bl is None or bl == 0
                                            else round(100.0 * (bl - lg) / bl, 2)),
            # (b) equal stockout days: inventory each policy needs
            "inventory_for_equal_stockouts": inv_needed,
            "lgbm_inventory_change_pct": (None if li is None or bi is None or bi == 0
                                          else round(100.0 * (li - bi) / bi, 2)),
        }
    result = {
        "period": {"start_day": start_day + 1, "end_day": end, "n_days": n_days, "n_items": n},
        "model_cutoff_day": model.cutoff_day,
        "rule": "order = max(0, ceil(m * sum q90 over next L+R days - on_hand - on_order))",
        "lead_time_days": L, "review_days": R, "initial_days_of_cover": cover,
        "multipliers": mults, "review_days_replayed": len(review_days),
        "points": points, "comparisons": comparisons,
        "note": "None = the target lies outside the traced range; widen the multipliers.",
        "forecast_seconds": forecast_seconds, "seconds": round(time.time() - t0, 2),
    }
    reports = cfg.paths.reports
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "simulation_frontier.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    df.to_csv(reports / "simulation_frontier.csv", index=False)
    a = comparisons["at_baseline_default"]
    log.info("frontier at baseline inventory %.0f: stockout days lgbm %s vs baseline %s; "
             "inventory for %d stockout days: lgbm %s vs baseline %s", a["inventory_units"],
             a["stockout_days_at_equal_inventory"]["lgbm"], a["stockout_days_at_equal_inventory"]["baseline"],
             a["stockout_days"], a["inventory_for_equal_stockouts"]["lgbm"],
             a["inventory_for_equal_stockouts"]["baseline"])
    with start_run(cfg, "simulation-frontier") as run:
        run.log_params({"multipliers": mults, "start_day": start_day, "n_days": n_days, "n_items": n})
        run.log_metrics({f"{r}_{k}": v for r in RUNS for k, v in
                         (("stockout_days_at_baseline_inventory",
                           a["stockout_days_at_equal_inventory"][r]),
                          ("inventory_for_baseline_stockouts", a["inventory_for_equal_stockouts"][r]))})
    return result
