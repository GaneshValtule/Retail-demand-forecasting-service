"""One-off start of the live system on the prepared history.

Resets the time-series tables (audit tables - promotions, data_quality,
pipeline_runs - are kept), loads items and actuals, trains and backtests the
first model, makes it live, sets up the inventory and writes the first
forecast and reorder recommendations at the last history day.

v2 (see ``ml_hooks``): also trains the stockout-risk classifier on a replayed
inventory panel (metrics -> ``model_versions.risk_*``), fits the anomaly
detector on the history and writes demand segments to ``items.segment``.
"""
from __future__ import annotations

import logging
import shutil
import time

import numpy as np
from sqlalchemy import delete

from .. import db
from ..config import Config
from . import common, ml_hooks
from .retrain import fit_and_backtest, register_model

log = logging.getLogger(__name__)

RESET_TABLES = [db.items, db.actuals, db.store_actuals, db.forecasts, db.recommendations,
                db.daily_error, db.monitoring, db.drift, db.anomalies]


def _reset_artifacts(cfg: Config) -> None:
    """Drop live-state artifacts of an earlier bootstrap (possibly on other data).

    Otherwise a re-bootstrap would merge the old stockout panel into the new one at the
    next retrain, or keep scoring with a classifier / detector fitted on other series.
    The model registry is kept (it is the version history).
    """
    from ..ml.anomaly import EXCLUSIONS_FILE
    for p in (ml_hooks.stockout_dir(cfg), ml_hooks.panel_path(cfg), ml_hooks.anomaly_path(cfg),
              common.inventory_file(cfg), cfg.paths.processed / EXCLUSIONS_FILE):
        if p.is_dir():
            shutil.rmtree(p)
        elif p.exists():
            p.unlink()


def bootstrap(cfg: Config) -> dict:
    with common.recorded_run(cfg, "bootstrap") as rec:
        out = _bootstrap(cfg, rec)
        rec["message"] = (f"live {out['version']} trained to d_{out['day']}, "
                          f"backtest WRMSSE {out['metrics'].get('wrmsse')}")
        return out


def _bootstrap(cfg: Config, rec: dict) -> dict:
    from ..data.store import load_dataset, load_state, save_state
    from ..decision.inventory import Inventory
    from ..models.lgbm import ForecastModel
    from ..models.tracking import start_run
    from ..monitoring.drift import drift_report

    timings = {}
    t0 = time.time()
    cfg.paths.ensure()
    eng = common.get_db(cfg)
    state = load_state(cfg)
    ds = load_dataset(cfg)
    T = ds.last_day
    if state.get("last_ingested") not in (None, T):
        log.warning("state last_ingested d_%s != data end d_%d", state.get("last_ingested"), T)
    dates = common.calendar_dates(ds)
    rec["day"] = dates[T - 1]

    _reset_artifacts(cfg)

    t1 = time.time()
    with start_run(cfg, f"bootstrap-d{T}") as run:
        bt_model, res = fit_and_backtest(cfg, ds, T)
        metrics = common.metrics_from_window(res)
        model = ForecastModel.from_config(cfg).fit(ds, cutoff=T)
        risk = ml_hooks.train_stockout_bootstrap(cfg, ds, T)
        metrics.update(ml_hooks.risk_metrics(risk.pop("result", None)))
        metrics["tuned"] = bool(model.tuned)
        run.log_params({"cutoff_day": T, "n_series": ds.n_series,
                        "num_boost_round": model.num_boost_round})
        run.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        version = register_model(cfg, eng, model, bt_model, metrics, ds,
                                 note=f"bootstrap at d_{T}", set_live=True, run=run)
    timings["train"] = round(time.time() - t1, 2)
    timings["stockout"] = risk.get("seconds")
    anomaly = ml_hooks.fit_anomaly_detector(cfg, ds, T)
    timings["anomaly_fit"] = anomaly["seconds"]

    # Swap the tables only now: training takes minutes (tens of minutes on real M5) and the
    # API keeps serving the previous data until the new model is ready.
    t2 = time.time()
    with eng.begin() as conn:
        for t in RESET_TABLES:
            conn.execute(delete(t))
    common.write_items(eng, ds)
    hist = int(cfg["mlops"]["db_history_days"])
    days = np.arange(max(1, T - hist + 1), T + 1)
    db.replace_rows(eng, db.actuals, common.actuals_frame(ds, days, dates))
    db.replace_rows(eng, db.store_actuals, common.store_actuals_frame(ds, np.arange(1, T + 1), dates))
    timings["load_tables"] = round(time.time() - t2, 2)

    t2 = time.time()
    cover = float(cfg["decision"]["initial_days_of_cover"])
    inv = Inventory.initial(ds.sales, cover)
    rows = drift_report(ds, (T - 364, T), (T - 27, T), cfg["mlops"]["monitoring"])
    db.replace_rows(eng, db.drift, common.drift_frame(rows, dates[T - 1]), where={"date": dates[T - 1]})
    fc = common.forecast_and_recommend(cfg, eng, ds, T, model, version, inv, T, dates)
    common.save_inventory(cfg, inv, T)
    timings["forecast"] = round(time.time() - t2, 2)

    state = load_state(cfg)
    state.update({"last_retrain_day": T, "inventory_start_day": T, "last_processed": T,
                  "bootstrapped_day": T})
    save_state(cfg, state)
    log.info("bootstrap done: %s live, data to d_%d", version, T)
    return {"day": T, "date": dates[T - 1].isoformat(), "version": version, "metrics": metrics,
            "n_series": ds.n_series, "forecast": fc, "timings": timings,
            "stockout": risk, "anomaly": anomaly,
            "seconds": round(time.time() - t0, 2)}

