"""Shared pieces of the live pipeline: DB writes, inventory state, forecast + reorder step.

Everything here is idempotent: rows for a day / run are deleted and rewritten
in one transaction (``db.replace_rows``), so re-running a day after a crash
gives the same tables.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import delete, insert, select

from .. import db
from ..config import Config
from ..data.dataset import Dataset

log = logging.getLogger(__name__)

KEEP_FORECAST_RUNS = 8


# -- basics ---------------------------------------------------------------
def get_db(cfg: Config):
    eng = db.get_engine(cfg.database_url)
    db.init_db(eng)
    return eng


def now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None, microsecond=0)


def calendar_dates(ds: Dataset) -> np.ndarray:
    """``datetime.date`` per calendar day; index ``d - 1``."""
    return np.array([ts.date() for ts in pd.to_datetime(ds.calendar["date"])], dtype=object)


def date_of(ds: Dataset, d: int) -> dt.date:
    return pd.Timestamp(ds.date_of(int(d))).date()


def horizon(cfg: Config) -> int:
    return int(cfg.horizon)


# -- pipeline_runs / data_quality ----------------------------------------
@contextmanager
def recorded_run(cfg: Config, kind: str):
    """Write one ``pipeline_runs`` row for the enclosed block.

    The block gets a dict ``rec`` and may set ``rec["day"]`` (date),
    ``rec["status"]`` and ``rec["message"]``. Exceptions are recorded as
    status ``failed`` and re-raised.
    """
    eng = get_db(cfg)
    rec = {"day": None, "status": "ok", "message": ""}
    started = now()
    try:
        yield rec
    except Exception as exc:
        rec["status"] = "failed"
        rec["message"] = f"{kind}: {type(exc).__name__}: {exc}"[:4000]
        raise
    finally:
        msg = rec["message"]
        if not msg.startswith(kind):
            msg = f"{kind}: {msg}" if msg else kind
        try:
            with eng.begin() as conn:
                conn.execute(insert(db.pipeline_runs).values(
                    started_at=started, finished_at=now(), day=rec["day"],
                    status=rec["status"][:16], message=msg))
        except Exception:
            log.exception("could not write pipeline_runs row")


def log_data_quality(eng, outcomes) -> None:
    rows = []
    for o in outcomes:
        notes = list(o.errors) + [f"warning: {w}" for w in o.warnings]
        rows.append({"created_at": now(), "file": o.file[:64], "d": o.d, "ok": bool(o.ok),
                     "errors": "; ".join(notes) or None})
    if rows:
        with eng.begin() as conn:
            conn.execute(insert(db.data_quality), rows)


# -- reference tables -----------------------------------------------------
def write_items(eng, ds: Dataset) -> None:
    items = ds.meta[["store_id", "item_id", "dept_id", "cat_id", "state_id"]].astype(str)
    _replace_all(eng, db.items, items)


def _replace_all(eng, table, df: pd.DataFrame) -> None:
    with eng.begin() as conn:
        conn.execute(delete(table))
        if len(df):
            records = df.to_dict(orient="records")
            for i in range(0, len(records), 5000):
                conn.execute(table.insert(), records[i:i + 5000])


def actuals_frame(ds: Dataset, days: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    days = np.asarray(days, dtype=np.int64)
    n = ds.n_series
    vals = ds.sales[:, days - 1]
    return pd.DataFrame({
        "store_id": np.repeat(ds.meta["store_id"].astype(str).to_numpy(), len(days)),
        "item_id": np.repeat(ds.meta["item_id"].astype(str).to_numpy(), len(days)),
        "date": np.tile(dates[days - 1], n),
        "sales": vals.reshape(-1).astype(np.float64),
    })


def store_actuals_frame(ds: Dataset, days: np.ndarray, dates: np.ndarray) -> pd.DataFrame:
    days = np.asarray(days, dtype=np.int64)
    stores = ds.meta["store_id"].astype(str).to_numpy()
    parts = []
    for s in np.unique(stores):
        tot = ds.sales[stores == s][:, days - 1].sum(axis=0).astype(np.float64)
        parts.append(pd.DataFrame({"store_id": s, "date": dates[days - 1], "sales": tot}))
    return pd.concat(parts, ignore_index=True)


def write_actuals(eng, ds: Dataset, days, dates) -> None:
    """Item and store actuals for ``days`` (idempotent per date)."""
    days = np.atleast_1d(np.asarray(days, dtype=np.int64))
    day_dates = list(dates[days - 1])
    db.replace_rows(eng, db.actuals, actuals_frame(ds, days, dates), where={"date": day_dates})
    db.replace_rows(eng, db.store_actuals, store_actuals_frame(ds, days, dates),
                    where={"date": day_dates})


def prune(eng, cfg: Config, today: dt.date) -> None:
    """Drop item actuals / recommendations older than ``db_history_days`` and old forecast runs."""
    keep_days = int(cfg["mlops"]["db_history_days"])
    cutoff = today - dt.timedelta(days=keep_days)
    with eng.begin() as conn:
        conn.execute(delete(db.actuals).where(db.actuals.c.date < cutoff))
        conn.execute(delete(db.recommendations).where(db.recommendations.c.run_date < cutoff))
        runs = [r[0] for r in conn.execute(
            select(db.forecasts.c.run_date).distinct().order_by(db.forecasts.c.run_date.desc()))]
        if len(runs) > KEEP_FORECAST_RUNS:
            conn.execute(delete(db.forecasts).where(
                db.forecasts.c.run_date <= runs[KEEP_FORECAST_RUNS]))


def drift_frame(rows: list[dict], date: dt.date) -> pd.DataFrame:
    return pd.DataFrame([{"date": date, "feature": r["feature"], "psi": r["psi"],
                          "status": r["status"]} for r in rows])


# -- model_versions / promotions -------------------------------------------
def _parse_ts(s) -> dt.datetime | None:
    if not s:
        return None
    t = dt.datetime.fromisoformat(str(s))
    return t.astimezone(dt.timezone.utc).replace(tzinfo=None) if t.tzinfo else t


def sync_model_versions(eng, registry) -> None:
    """Rewrite ``model_versions`` from the registry so ``is_live`` matches ``live.json``."""
    live = registry.live_version()
    rows = []
    for info in registry.versions():
        m = info.get("metrics") or {}
        cutoff = info.get("cutoff_date")
        rows.append({
            "version": info["version"], "created_at": _parse_ts(info.get("created_at")),
            "cutoff_date": dt.date.fromisoformat(cutoff[:10]) if cutoff else None,
            "wrmsse": m.get("wrmsse"), "baseline_wrmsse": m.get("baseline_wrmsse"),
            "wape": m.get("wape"), "baseline_wape": m.get("baseline_wape"),
            "coverage": m.get("coverage"),
            "risk_pr_auc": m.get("risk_pr_auc"), "risk_baseline_pr_auc": m.get("risk_baseline_pr_auc"),
            "risk_recall_top50": m.get("risk_recall_top50"), "tuned": bool(m.get("tuned", False)),
            "mlflow_run_id": info.get("mlflow_run_id"), "git_commit": (info.get("git_commit") or "")[:64],
            "is_live": info["version"] == live,
        })
    _replace_all(eng, db.model_versions, pd.DataFrame(rows))


def log_promotion(eng, *, candidate_version: str, live_version: str | None, promoted: bool,
                  reason: str, candidate_wrmsse, live_wrmsse, candidate_coverage) -> None:
    def f(x):
        return None if x is None or not np.isfinite(x) else float(x)
    with eng.begin() as conn:
        conn.execute(insert(db.promotions).values(
            created_at=now(), candidate_version=candidate_version, live_version=live_version,
            promoted=bool(promoted), reason=reason, candidate_wrmsse=f(candidate_wrmsse),
            live_wrmsse=f(live_wrmsse), candidate_coverage=f(candidate_coverage)))


def metrics_from_window(res) -> dict:
    """Flatten a ``WindowResult`` into the metrics stored with a model version."""
    lg, sn = res.metrics.get("lgbm") or {}, res.metrics.get("snaive") or {}
    return {"wrmsse": lg.get("wrmsse"), "baseline_wrmsse": sn.get("wrmsse"),
            "wape": lg.get("wape"), "baseline_wape": sn.get("wape"),
            "coverage": lg.get("coverage"), "baseline_coverage": sn.get("coverage"),
            "window_origin": int(res.origin)}


# -- inventory state ----------------------------------------------------------
def inventory_file(cfg: Config) -> Path:
    return cfg.paths.artifacts / "inventory.json"


def load_inventory(cfg: Config):
    """(Inventory, day) where ``day`` is the last day fully applied, or (None, None)."""
    from ..decision.inventory import Inventory
    f = inventory_file(cfg)
    if not f.exists():
        return None, None
    blob = json.loads(f.read_text(encoding="utf-8"))
    return Inventory.from_dict(blob["inventory"]), int(blob["day"])


def save_inventory(cfg: Config, inv, day: int) -> None:
    f = inventory_file(cfg)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps({"day": int(day), "inventory": inv.to_dict()}), encoding="utf-8")
    tmp.replace(f)


# -- forecast + recommendations -------------------------------------------------
def forecast_and_recommend(cfg: Config, eng, ds: Dataset, d: int, model, version: str, inv,
                           inventory_start_day: int, dates: np.ndarray) -> dict:
    """Forecast ``d+1..d+H`` from data to ``d``, write forecasts and recommendations.

    On review days (``(d - inventory_start_day) % review_days == 0``) the
    recommended orders are placed into ``inv`` (mutated in place).
    """
    from ..decision.reorder import reorder_quantity, stockout_flag
    from ..models.lgbm import ForecastModel

    t0 = time.time()
    H = horizon(cfg)
    dcfg = cfg["decision"]
    L, R = int(dcfg["lead_time_days"]), int(dcfg["review_days"])
    meta = ds.meta
    n = ds.n_series
    run_date = dates[d - 1]

    pred = model.forecast(ds.truncate(d), origin=d, horizon=H)
    rows = pred["row"].to_numpy()
    tgt = pred["d"].to_numpy().astype(np.int64)
    fc = pd.DataFrame({
        "run_date": run_date,
        "store_id": meta["store_id"].astype(str).to_numpy()[rows],
        "item_id": meta["item_id"].astype(str).to_numpy()[rows],
        "date": dates[tgt - 1],
        "horizon": (tgt - d).astype(int),
        "q10": pred["q10"].astype(float).to_numpy(), "q50": pred["q50"].astype(float).to_numpy(),
        "q90": pred["q90"].astype(float).to_numpy(), "point": pred["point"].astype(float).to_numpy(),
        "model_version": version,
    })
    db.replace_rows(eng, db.forecasts, fc, where={"run_date": run_date})

    q90 = np.nan_to_num(ForecastModel.to_matrix(pred, "q90", n), nan=0.0)
    on_hand = inv.on_hand.copy()
    on_order = inv.on_order.copy()
    qty = reorder_quantity(q90, on_hand, on_order, L, R)
    flag = stockout_flag(q90, on_hand, L)
    review = (d - int(inventory_start_day)) % R == 0
    rec = pd.DataFrame({
        "run_date": run_date,
        "store_id": meta["store_id"].astype(str).to_numpy(),
        "item_id": meta["item_id"].astype(str).to_numpy(),
        "dept_id": meta["dept_id"].astype(str).to_numpy(),
        "cat_id": meta["cat_id"].astype(str).to_numpy(),
        "on_hand": on_hand.astype(float), "on_order": on_order.astype(float),
        "demand_q90": q90[:, :L + R].sum(axis=1).astype(float),
        "demand_q90_lead": q90[:, :L].sum(axis=1).astype(float),
        "order_qty": qty.astype(float), "stockout_flag": flag.astype(bool),
        "is_review_day": bool(review),
    })
    if review:
        inv.place(d, qty, L)
    # v2: stockout risk (state at the end of d, after today's order) and demand segments
    from . import ml_hooks
    info = {}
    try:
        prob = ml_hooks.stockout_probabilities(cfg, ds, d, inv, pred, int(inventory_start_day))
    except Exception as exc:  # never lose the forecast/recommendations because of the classifier
        log.exception("stockout risk scoring failed for d_%d", d)
        prob, info["risk_error"] = None, str(exc)[:200]
    names = ml_hooks.segment_names(model, ds, d)
    rec["stockout_prob"] = prob.astype(float) if prob is not None else None
    rec["segment"] = names if names is not None else None
    db.replace_rows(eng, db.recommendations, rec, where={"run_date": run_date})
    if names is not None:
        ml_hooks.write_item_segments(eng, ds, names)
    return {"run_date": run_date.isoformat(), "review_day": bool(review),
            "units_ordered": float(qty.sum()) if review else 0.0,
            "n_stockout_flags": int(flag.sum()),
            "n_high_risk": int((prob >= 0.5).sum()) if prob is not None else None,
            **info, "seconds": round(time.time() - t0, 2)}


def live_model(cfg: Config):
    from ..models.registry import Registry
    reg = Registry(cfg)
    model, info = reg.load()
    return model, info["version"]
