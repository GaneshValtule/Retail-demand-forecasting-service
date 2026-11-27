"""Daily batch: ingest new feed files and process each new day in order.

For every day ``d`` after ``state["last_processed"]`` up to the last ingested
day:

1. item and store actuals for ``d``; anomaly scoring of ``d`` (``anomalies`` table,
   training exclusions) with the detector fitted at the last (re)training day;
2. ``daily_error`` of the previous run's horizon-1 forecast, ``monitoring``
   (WAPE 7d / 28d, coverage 28d) and ``drift`` (PSI of sales and price, last
   28 days vs the live model's training window);
3. inventory: receive arrivals for ``d``, consume ``d``'s sales;
4. retrain if due (``d - last_retrain_day >= mlops.retrain_every_days``);
5. forecast from ``d`` with the live model, recommendations (+ stockout risk and
   segment), orders placed on review days; inventory saved with ``day = d``; ``state["last_processed"] = d``.

Restart safety: every table write replaces the rows of its day/run, the
inventory file records the last day applied to it (a day already applied is
not applied twice), and state is advanced only after a day is complete.
"""
from __future__ import annotations

import datetime as dt
import logging
import time

import pandas as pd
from sqlalchemy import select

from .. import db
from ..config import Config
from . import common, ml_hooks

log = logging.getLogger(__name__)


def tick(cfg: Config) -> dict:
    """Release the next held-back day into the inbox, then run the daily pipeline."""
    from ..data.feed import release_next_day
    released = release_next_day(cfg)
    out = run_daily(cfg)
    out["released"] = released
    return out


def run_daily(cfg: Config) -> dict:
    with common.recorded_run(cfg, "daily") as rec:
        out = _run_daily(cfg, rec)
        parts = []
        if out["processed"]:
            parts.append(f"processed d_{out['processed'][0]}..d_{out['processed'][-1]}")
        if out["rejected"]:
            parts.append("rejected " + ", ".join(r["file"] for r in out["rejected"]))
            rec["status"] = "warning"
        for r in out["retrain"]:
            parts.append(f"retrain d_{r['day']}: {r['status']}")
        if not parts:
            parts.append("nothing new")
            rec["status"] = "noop"
        rec["message"] = "; ".join(parts)
        return out


def _run_daily(cfg: Config, rec: dict) -> dict:
    from ..data.feed import ingest_inbox
    from ..data.store import load_dataset, load_state

    t0 = time.time()
    eng = common.get_db(cfg)
    outcomes = ingest_inbox(cfg)
    common.log_data_quality(eng, outcomes)
    rejected = [{"file": o.file, "d": o.d, "errors": o.errors} for o in outcomes if not o.ok]

    state = load_state(cfg)
    if state.get("last_processed") is None:
        raise RuntimeError("live system not bootstrapped - run `bootstrap` first")
    ds = load_dataset(cfg)
    start, end = int(state["last_processed"]) + 1, ds.last_day
    dates = common.calendar_dates(ds)
    out = {"ingested": [o.d for o in outcomes if o.ok], "rejected": rejected, "processed": [],
           "retrain": [], "days": []}
    for d in range(start, end + 1):
        rec["day"] = dates[d - 1]
        info = process_day(cfg, eng, ds, d, dates)
        out["processed"].append(d)
        out["days"].append(info)
        if info.get("retrain") and info["retrain"]["status"] != "skipped":
            out["retrain"].append(info["retrain"])
    if out["processed"]:
        common.prune(eng, cfg, dates[end - 1])
    elif rec["day"] is None and state.get("last_processed"):
        rec["day"] = dates[int(state["last_processed"]) - 1]
    out["seconds"] = round(time.time() - t0, 2)
    return out


def _previous_forecast(eng, run_date: dt.date, target: dt.date) -> pd.DataFrame:
    f = db.forecasts.c
    q = select(f.store_id, f.item_id, f.point, f.q10, f.q90, f.model_version).where(
        f.run_date == run_date, f.date == target)
    with eng.connect() as conn:
        return pd.DataFrame(conn.execute(q).fetchall(),
                            columns=["store_id", "item_id", "point", "q10", "q90", "model_version"])


def _recent_daily_error(eng, since: dt.date) -> pd.DataFrame:
    t = db.daily_error
    with eng.connect() as conn:
        rows = conn.execute(select(t).where(t.c.date >= since)).fetchall()
    return pd.DataFrame(rows, columns=[c.name for c in t.columns])


def process_day(cfg: Config, eng, ds, d: int, dates) -> dict:
    """Process one newly ingested day ``d`` (see module docstring)."""
    from ..data.store import load_state, save_state
    from ..monitoring.drift import drift_report
    from ..monitoring.live import daily_error_rows, rolling_metrics
    from .retrain import retrain

    t0 = time.time()
    day_date = dates[d - 1]
    info = {"day": d, "date": day_date.isoformat()}
    model, version = common.live_model(cfg)

    # 1. actuals
    common.write_actuals(eng, ds, [d], dates)
    try:
        info["anomalies"] = ml_hooks.score_anomalies(cfg, eng, ds, d, dates)
    except Exception as exc:  # anomaly scoring must not block the day
        log.exception("anomaly scoring failed for d_%d", d)
        info["anomalies"] = {"status": "failed", "reason": str(exc)[:200]}

    # 2. live error, monitoring, drift
    prev = _previous_forecast(eng, dates[d - 2], day_date)
    err = daily_error_rows(day_date, ds.meta, ds.sales[:, d - 1], prev)
    db.replace_rows(eng, db.daily_error, err, where={"date": day_date})
    hist = _recent_daily_error(eng, day_date - dt.timedelta(days=27))
    m = rolling_metrics(hist, day_date)
    db.replace_rows(eng, db.monitoring, pd.DataFrame([{"date": day_date, **m, "model_version": version}]),
                    where={"date": day_date})
    info["monitoring"] = m
    cut = int(model.cutoff_day)
    drift = drift_report(ds.truncate(d), (cut - 364, cut), (d - 27, d), cfg["mlops"]["monitoring"])
    db.replace_rows(eng, db.drift, common.drift_frame(drift, day_date), where={"date": day_date})
    info["drift"] = {r["feature"]: r["status"] for r in drift}

    # 3. inventory
    inv, inv_day = common.load_inventory(cfg)
    if inv is None:
        raise RuntimeError("inventory state missing - run `bootstrap` first")
    state = load_state(cfg)
    if inv_day >= d:
        # Crash after the inventory was saved: forecasts / recommendations for d
        # were written before it, so only the state still needs advancing.
        log.info("d_%d already applied to inventory; marking processed", d)
    else:
        inv.receive(d)
        stats = inv.consume(ds.sales[:, d - 1])
        info["stockouts"] = stats.n_stockouts

        # 4. retrain if due
        last = state.get("last_retrain_day")
        every = int(cfg["mlops"]["retrain_every_days"])
        if last is None or d - int(last) >= every:
            info["retrain"] = retrain(cfg, ds=ds.truncate(d), day=d, record_run=False)
            if info["retrain"].get("promoted"):
                model, version = common.live_model(cfg)
            state = load_state(cfg)

        # 5. forecast + recommendations (+ orders on review days)
        info["forecast"] = common.forecast_and_recommend(
            cfg, eng, ds, d, model, version, inv, int(state["inventory_start_day"]), dates)
        common.save_inventory(cfg, inv, d)

    state["last_processed"] = d
    save_state(cfg, state)
    info["model_version"] = version
    info["seconds"] = round(time.time() - t0, 2)
    log.info("processed d_%d (%s) in %.1fs", d, day_date, info["seconds"])
    return info
