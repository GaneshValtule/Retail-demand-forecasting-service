"""Read-only HTTP API over the forecast store (see docs/CONTRACTS.md, "API layer").

Run: ``uvicorn retail_forecast.api.main:app``. The database URL comes from
``DATABASE_URL`` (via ``load_config``); the engine is created lazily on the
first request so tests can set the environment or override ``get_engine_dep``.
"""
from __future__ import annotations

import datetime as dt
import logging
import math
import threading
import time
from functools import lru_cache
from typing import Any, Callable

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import TypeAdapter
from sqlalchemy import Date, Integer, and_, cast, func, literal_column, select, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import DBAPIError, SQLAlchemyError

from .. import db
from ..config import Config, load_config
from . import schemas as S

log = logging.getLogger(__name__)

HISTORY_DAYS = 90          # actuals shown before the forecast
PROMOTIONS_LIMIT = 20
ANOMALY_DAYS = 30          # /metrics anomalies window, ending at the latest actual
ANOMALY_LIMIT = 100
TREND_WEEKS = 8            # /items trend_8w: weekly sums ending at the latest actual
HIGH_RISK_PROB = 0.5       # /overview n_high_risk threshold on stockout_prob
CACHE_TTL_SECONDS = 30.0


# --------------------------------------------------------------------------- deps

@lru_cache(maxsize=1)
def get_config() -> Config:
    return load_config()


def get_engine_dep(cfg: Config = Depends(get_config)) -> Engine:
    return db.get_engine(cfg.database_url)


# --------------------------------------------------------------------------- cache

class TTLCache:
    """Tiny in-process cache. Values are recomputed after ``ttl`` seconds.

    * single flight: when an entry expires only one thread recomputes it; the others
      wait for that result instead of all querying the DB at once (stampede);
    * stale on error: if recomputing fails with a database error (Postgres restart,
      pool exhausted while the pipeline writes) the last good value is served for up to
      ``stale_ttl`` seconds instead of a 503.
    """

    def __init__(self, ttl: float, stale_ttl: float = 600.0):
        self.ttl = ttl
        self.stale_ttl = stale_ttl
        self._data: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self._key_locks: dict[Any, threading.Lock] = {}

    def _fresh(self, key: Any, now: float):
        with self._lock:
            hit = self._data.get(key)
        return hit if hit is not None and now - hit[0] < self.ttl else None

    def get_or_set(self, key: Any, fn: Callable[[], Any]) -> Any:
        hit = self._fresh(key, time.monotonic())
        if hit is not None:
            return hit[1]
        with self._lock:
            key_lock = self._key_locks.setdefault(key, threading.Lock())
        with key_lock:
            now = time.monotonic()
            hit = self._fresh(key, now)       # another thread may have just filled it
            if hit is not None:
                return hit[1]
            try:
                value = fn()
            except SQLAlchemyError:
                with self._lock:
                    stale = self._data.get(key)
                if stale is not None and now - stale[0] < self.stale_ttl:
                    log.warning("database error; serving cached value for %s", key[1:3])
                    return stale[1]
                raise
            with self._lock:
                if len(self._data) > 1024:
                    self._data.clear()
                    self._key_locks = {key: key_lock}
                self._data[key] = (now, value)
            return value

    def clear(self) -> None:
        with self._lock:
            self._data.clear()


cache = TTLCache(CACHE_TTL_SECONDS)


def _key(engine: Engine, *parts: Any) -> tuple:
    return (engine.url.render_as_string(hide_password=True), *parts)


@lru_cache(maxsize=None)
def _adapter(model: Any) -> TypeAdapter:
    return TypeAdapter(model)


def _cached_json(key: tuple, load: Callable[[], Any], model: Any) -> Response:
    """Cache the validated, serialised body: large lists skip re-validation on hits."""
    def build() -> bytes:
        adapter = _adapter(model)
        return adapter.dump_json(adapter.validate_python(load()))
    return Response(content=cache.get_or_set(("json", *key), build), media_type="application/json")


# --------------------------------------------------------------------------- app

app = FastAPI(title="Retail demand forecasting API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"], allow_headers=["*"])


@app.exception_handler(SQLAlchemyError)
async def _db_error(request: Request, exc: SQLAlchemyError) -> JSONResponse:
    log.warning("database error on %s: %s", request.url.path, exc)
    detail = ("Database unavailable or not initialised"
              if isinstance(exc, DBAPIError) else "Database error")
    return JSONResponse(status_code=503, content={"detail": detail})


# --------------------------------------------------------------------------- helpers

def _num(x: Any, default: float | None = None) -> float | None:
    if x is None:
        return default
    x = float(x)
    return default if math.isnan(x) or math.isinf(x) else x


def _bool(x: Any) -> bool:
    return bool(x) if x is not None else False


def _as_date(x: Any) -> dt.date | None:
    if x is None or isinstance(x, dt.date) and not isinstance(x, dt.datetime):
        return x
    if isinstance(x, dt.datetime):
        return x.date()
    return dt.date.fromisoformat(str(x)[:10])


def _stores(engine: Engine) -> list[dict]:
    def load() -> list[dict]:
        t = db.items
        q = (select(t.c.store_id, t.c.state_id, func.count().label("n"))
             .group_by(t.c.store_id, t.c.state_id).order_by(t.c.store_id))
        with engine.connect() as conn:
            rows = conn.execute(q).all()
        return [{"store_id": r.store_id, "state_id": r.state_id, "n_items": int(r.n)} for r in rows]
    return cache.get_or_set(_key(engine, "stores"), load)


def _require_store(engine: Engine, store: str) -> dict:
    for s in _stores(engine):
        if s["store_id"] == store:
            return s
    # The cache may predate a newly loaded store: confirm against the table.
    with engine.connect() as conn:
        found = conn.execute(select(db.items.c.store_id)
                             .where(db.items.c.store_id == store).limit(1)).first()
    if found is None:
        raise HTTPException(status_code=404, detail=f"Unknown store '{store}'")
    cache.clear()
    for s in _stores(engine):
        if s["store_id"] == store:
            return s
    # items is being rewritten right now (bootstrap): answer with what the table said
    return {"store_id": store, "state_id": None, "n_items": 0}


def _latest_runs(engine: Engine, store: str) -> tuple[dt.date | None, dt.date | None]:
    """(latest forecasts run_date, latest recommendations run_date) for a store.

    ``max(run_date) WHERE store_id = ?`` is answered from the primary-key index
    (run_date leads) by a backward scan that stops at the first match.
    """
    def load():
        with engine.connect() as conn:
            f = conn.execute(select(func.max(db.forecasts.c.run_date))
                             .where(db.forecasts.c.store_id == store)).scalar()
            r = conn.execute(select(func.max(db.recommendations.c.run_date))
                             .where(db.recommendations.c.store_id == store)).scalar()
        return _as_date(f), _as_date(r)
    return cache.get_or_set(_key(engine, "runs", store), load)


def _live_model(conn: Connection):
    t = db.model_versions
    return conn.execute(select(t).where(t.c.is_live.is_(True))
                        .order_by(t.c.created_at.desc()).limit(1)).first()


def _rec_dict(r) -> dict:
    return {
        "on_hand": _num(r.on_hand, 0.0),
        "on_order": _num(r.on_order, 0.0),
        "demand_q90": _num(r.demand_q90, 0.0),
        "order_qty": _num(r.order_qty, 0.0),
        "stockout_flag": _bool(r.stockout_flag),
        "stockout_prob": _num(r.stockout_prob),
    }


def _risk_order(row: dict) -> tuple:
    """Sort key: stockout_prob desc (nulls last), then order_qty desc, then item_id."""
    p = row["stockout_prob"]
    return (p is None, -(p or 0.0), -row["order_qty"], row["item_id"])


# --------------------------------------------------------------------------- endpoints

@app.get("/health", response_model=S.HealthResponse)
def health(engine: Engine = Depends(get_engine_dep)) -> dict:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    except Exception as exc:  # noqa: BLE001 - any failure means the DB is unreachable
        log.warning("health: database unreachable: %s", exc)
        return {"status": "degraded", "db": False, "model_version": None}
    try:
        if not db.has_schema(engine):
            return {"status": "degraded", "db": True, "model_version": None}
        with engine.connect() as conn:
            live = _live_model(conn)
    except Exception as exc:  # noqa: BLE001
        log.warning("health: schema check failed: %s", exc)
        return {"status": "degraded", "db": True, "model_version": None}
    return {"status": "ok", "db": True, "model_version": live.version if live else None}


@app.get("/stores", response_model=list[S.Store])
def stores(engine: Engine = Depends(get_engine_dep)) -> Response:
    return _cached_json(_key(engine, "stores"), lambda: _stores(engine), list[S.Store])


def _weekly_trends(conn: Connection, store: str) -> dict[str, list[float]] | None:
    """Weekly unit sales per item for the last TREND_WEEKS complete weeks, oldest first.

    Weeks are 7-day buckets ending at the store's latest ``actuals.date``. One
    aggregate query per store (GROUP BY item_id, bucket); ``None`` when the store
    has no actuals. Items missing from a bucket get 0.

    ``max(actuals.date) WHERE store_id`` cannot use the (store_id, item_id, date)
    key and is a full scan on Postgres, so the anchor is first taken from
    ``store_actuals`` (index lookup; the pipeline writes both tables for each day)
    and confirmed by the aggregate's own max(date). Only if item actuals lag the
    store totals is the exact max computed and the aggregate re-run.
    """
    a, sa = db.actuals, db.store_actuals
    anchor = _as_date(conn.execute(select(func.max(sa.c.date))
                                   .where(sa.c.store_id == store)).scalar())
    if anchor is not None:
        out, seen = _trend_query(conn, store, anchor)
        if seen == anchor:
            return out
    latest = _as_date(conn.execute(select(func.max(a.c.date))
                                   .where(a.c.store_id == store)).scalar())
    if latest is None:
        return None
    return _trend_query(conn, store, latest)[0]


def _trend_query(conn: Connection, store: str,
                 latest: dt.date) -> tuple[dict[str, list[float]], dt.date | None]:
    """Weekly sums for the TREND_WEEKS weeks ending at ``latest``; also the max date seen."""
    a, dialect = db.actuals, conn.dialect.name
    start = latest - dt.timedelta(days=7 * TREND_WEEKS)
    # Inline the date (a date object from the DB, so plain ISO digits) rather than binding it:
    # the expression must be textually identical in SELECT and GROUP BY for Postgres.
    iso = latest.isoformat()
    if dialect == "sqlite":
        days_ago = cast(func.julianday(literal_column(f"'{iso}'")) - func.julianday(a.c.date),
                        Integer)
    else:  # Postgres: date - date is an integer number of days
        days_ago = literal_column(f"DATE '{iso}'", Date) - a.c.date
    bucket = (days_ago // literal_column("7", Integer)).label("bucket")
    q = (select(a.c.item_id, bucket, func.sum(a.c.sales).label("s"),
                func.max(a.c.date).label("last"))
         .where(a.c.store_id == store, a.c.date > start, a.c.date <= latest)
         .group_by(a.c.item_id, bucket))
    out: dict[str, list[float]] = {}
    seen: dt.date | None = None
    for r in conn.execute(q):
        last = _as_date(r.last)
        seen = last if seen is None or last > seen else seen
        b = int(r.bucket)
        if 0 <= b < TREND_WEEKS:
            out.setdefault(r.item_id, [0.0] * TREND_WEEKS)[TREND_WEEKS - 1 - b] = _num(r.s, 0.0)
    return out, seen


@app.get("/items", response_model=S.ItemsResponse)
def items(store: str = Query(...), engine: Engine = Depends(get_engine_dep)) -> Response:
    _require_store(engine, store)
    run_date, rec_run = _latest_runs(engine, store)

    def load() -> dict:
        it, f, rc = db.items, db.forecasts, db.recommendations
        with engine.connect() as conn:
            item_rows = conn.execute(select(it.c.item_id, it.c.dept_id, it.c.cat_id,
                                            it.c.segment)
                                     .where(it.c.store_id == store).order_by(it.c.item_id)).all()
            sums: dict[str, float] = {}
            if run_date is not None:
                sums = {r.item_id: _num(r.s, 0.0) for r in conn.execute(
                    select(f.c.item_id, func.sum(f.c.q50).label("s"))
                    .where(f.c.run_date == run_date, f.c.store_id == store)
                    .group_by(f.c.item_id))}
            recs = {}
            if rec_run is not None:
                recs = {r.item_id: r for r in conn.execute(
                    select(rc.c.item_id, rc.c.on_hand, rc.c.stockout_flag, rc.c.stockout_prob,
                           rc.c.segment)
                    .where(rc.c.run_date == rec_run, rc.c.store_id == store))}
            trends = _weekly_trends(conn, store)
        zeros = [0.0] * TREND_WEEKS if trends is not None else []
        out = []
        for r in item_rows:
            rec = recs.get(r.item_id)
            out.append({
                "item_id": r.item_id, "dept_id": r.dept_id, "cat_id": r.cat_id,
                "on_hand": _num(rec.on_hand, 0.0) if rec else 0.0,
                "forecast_28d": sums.get(r.item_id, 0.0),
                "stockout_flag": _bool(rec.stockout_flag) if rec else False,
                "stockout_prob": _num(rec.stockout_prob) if rec else None,
                "segment": r.segment or (rec.segment if rec else None),
                "trend_8w": trends.get(r.item_id, zeros) if trends is not None else [],
            })
        return {"store_id": store, "run_date": run_date, "items": out}

    return _cached_json(_key(engine, "items", store, run_date, rec_run), load, S.ItemsResponse)


@app.get("/forecast", response_model=S.ForecastResponse)
def forecast(store: str = Query(...), item: str = Query(...),
             engine: Engine = Depends(get_engine_dep)) -> dict:
    _require_store(engine, store)
    run_date, rec_run = _latest_runs(engine, store)
    it, a, f, rc = db.items, db.actuals, db.forecasts, db.recommendations
    with engine.connect() as conn:
        known = conn.execute(select(it.c.item_id, it.c.segment)
                             .where(it.c.store_id == store, it.c.item_id == item)).first()
        if known is None:
            raise HTTPException(status_code=404, detail=f"Unknown item '{item}' in store '{store}'")

        history = []
        last = conn.execute(select(func.max(a.c.date))
                            .where(a.c.store_id == store, a.c.item_id == item)).scalar()
        if last is not None:
            start = _as_date(last) - dt.timedelta(days=HISTORY_DAYS - 1)
            history = [{"date": r.date, "sales": _num(r.sales, 0.0)} for r in conn.execute(
                select(a.c.date, a.c.sales)
                .where(a.c.store_id == store, a.c.item_id == item, a.c.date >= start)
                .order_by(a.c.date))]

        points, model_version = [], None
        if run_date is not None:
            rows = conn.execute(
                select(f.c.date, f.c.q10, f.c.q50, f.c.q90, f.c.point, f.c.model_version)
                .where(f.c.run_date == run_date, f.c.store_id == store, f.c.item_id == item)
                .order_by(f.c.date)).all()
            for r in rows:
                q50 = _num(r.q50, 0.0)
                points.append({"date": r.date, "q10": _num(r.q10, q50), "q50": q50,
                               "q90": _num(r.q90, q50), "point": _num(r.point, q50)})
                model_version = model_version or r.model_version

        recommendation, segment = None, known.segment
        if rec_run is not None:
            r = conn.execute(select(rc).where(rc.c.run_date == rec_run, rc.c.store_id == store,
                                              rc.c.item_id == item)).first()
            if r is not None:
                recommendation = _rec_dict(r)
                segment = segment or r.segment

    return {"store_id": store, "item_id": item, "run_date": run_date, "segment": segment,
            "model_version": model_version, "history": history, "forecast": points,
            "recommendation": recommendation}


@app.get("/recommendations", response_model=S.RecommendationsResponse)
def recommendations(store: str = Query(...), engine: Engine = Depends(get_engine_dep),
                    cfg: Config = Depends(get_config)) -> Response:
    _require_store(engine, store)
    _, rec_run = _latest_runs(engine, store)
    decision = cfg.raw.get("decision", {})
    lead, review = decision.get("lead_time_days"), decision.get("review_days")

    def load() -> dict:
        rc, it = db.recommendations, db.items
        out = []
        if rec_run is not None:
            q = (select(rc.c.item_id, rc.c.dept_id, rc.c.cat_id, rc.c.on_hand, rc.c.on_order,
                        rc.c.demand_q90, rc.c.order_qty, rc.c.stockout_flag, rc.c.stockout_prob,
                        rc.c.segment, it.c.dept_id.label("item_dept"), it.c.cat_id.label("item_cat"),
                        it.c.segment.label("item_segment"))
                 .select_from(rc.outerjoin(it, and_(it.c.store_id == rc.c.store_id,
                                                    it.c.item_id == rc.c.item_id)))
                 .where(rc.c.run_date == rec_run, rc.c.store_id == store))
            with engine.connect() as conn:
                for r in conn.execute(q):
                    out.append({"item_id": r.item_id,
                                "dept_id": r.dept_id or r.item_dept or "",
                                "cat_id": r.cat_id or r.item_cat or "",
                                "segment": r.segment or r.item_segment,
                                **_rec_dict(r)})
            out.sort(key=_risk_order)
        return {"store_id": store, "run_date": rec_run,
                "lead_time_days": int(lead) if lead is not None else None,
                "review_days": int(review) if review is not None else None,
                "items": out}

    return _cached_json(_key(engine, "recommendations", store, rec_run), load,
                        S.RecommendationsResponse)


@app.get("/overview", response_model=S.OverviewResponse)
def overview(store: str = Query(...), engine: Engine = Depends(get_engine_dep)) -> Response:
    meta = _require_store(engine, store)
    run_date, rec_run = _latest_runs(engine, store)

    def load() -> dict:
        sa, f, rc = db.store_actuals, db.forecasts, db.recommendations
        series: dict[dt.date, dict] = {}

        def point(d) -> dict:
            d = _as_date(d)
            return series.setdefault(d, {"date": d, "actual": None, "q10": None,
                                         "q50": None, "q90": None})

        n_at_risk = n_high_risk = None
        with engine.connect() as conn:
            last = conn.execute(select(func.max(sa.c.date)).where(sa.c.store_id == store)).scalar()
            if last is not None:
                start = _as_date(last) - dt.timedelta(days=HISTORY_DAYS - 1)
                for r in conn.execute(select(sa.c.date, sa.c.sales)
                                      .where(sa.c.store_id == store, sa.c.date >= start)):
                    point(r.date)["actual"] = _num(r.sales)
            if run_date is not None:
                for r in conn.execute(
                        select(f.c.date, func.sum(f.c.q10).label("q10"),
                               func.sum(f.c.q50).label("q50"), func.sum(f.c.q90).label("q90"))
                        .where(f.c.run_date == run_date, f.c.store_id == store)
                        .group_by(f.c.date)):
                    p = point(r.date)
                    p.update(q10=_num(r.q10), q50=_num(r.q50), q90=_num(r.q90))
            if rec_run is not None:
                n_at_risk = int(conn.execute(
                    select(func.count()).select_from(rc)
                    .where(rc.c.run_date == rec_run, rc.c.store_id == store,
                           rc.c.stockout_flag.is_(True))).scalar() or 0)
                n_high_risk = int(conn.execute(
                    select(func.count()).select_from(rc)
                    .where(rc.c.run_date == rec_run, rc.c.store_id == store,
                           rc.c.stockout_prob >= HIGH_RISK_PROB)).scalar() or 0)
        return {"store_id": store, "run_date": run_date, "n_items": meta["n_items"],
                "n_at_risk": n_at_risk, "n_high_risk": n_high_risk, "series": [series[d] for d in sorted(series)]}

    return _cached_json(_key(engine, "overview", store, run_date, rec_run), load, S.OverviewResponse)


def _alerts(cfg: Config, live: dict | None, drift_rows: list[dict],
            latest_run: dt.date | None, latest_actual: dt.date | None) -> list[dict]:
    mon = cfg.raw.get("mlops", {}).get("monitoring", {})
    alerts: list[dict] = []

    wape = live.get("wape_28d") if live else None
    w_crit, w_warn = mon.get("wape_critical"), mon.get("wape_warning")
    if wape is not None:
        if w_crit is not None and wape >= w_crit:
            alerts.append({"level": "critical",
                           "message": f"Live WAPE (28d) is {wape:.1%}, above the critical "
                                      f"threshold of {w_crit:.0%}"})
        elif w_warn is not None and wape >= w_warn:
            alerts.append({"level": "warning",
                           "message": f"Live WAPE (28d) is {wape:.1%}, above the warning "
                                      f"threshold of {w_warn:.0%}"})

    p_crit, p_warn = mon.get("psi_critical"), mon.get("psi_warning")
    for r in drift_rows:
        psi = r["psi"]
        if psi is None:
            continue
        if p_crit is not None and psi >= p_crit:
            alerts.append({"level": "critical",
                           "message": f"Drift in '{r['feature']}': PSI {psi:.3f} on {r['date']} "
                                      f"(critical threshold {p_crit})"})
        elif p_warn is not None and psi >= p_warn:
            alerts.append({"level": "warning",
                           "message": f"Drift in '{r['feature']}': PSI {psi:.3f} on {r['date']} "
                                      f"(warning threshold {p_warn})"})

    if latest_actual is not None:
        lead = int(cfg.raw.get("decision", {}).get("lead_time_days") or 3)
        if latest_run is None:
            alerts.append({"level": "critical",
                           "message": f"No forecast has been produced (actuals up to {latest_actual})"})
        else:
            gap = (latest_actual - latest_run).days
            if gap >= 1:
                alerts.append({"level": "critical" if gap >= lead else "warning",
                               "message": f"No forecast for {gap} day{'s' if gap != 1 else ''}: "
                                          f"latest run {latest_run}, latest actuals {latest_actual}"})
    return alerts


def _anomalies(conn: Connection, latest_actual: dt.date | None) -> list[dict]:
    """Flagged anomalies in the ANOMALY_DAYS ending at the latest actual, newest first."""
    an = db.anomalies
    anchor = latest_actual or _as_date(conn.execute(select(func.max(an.c.date))).scalar())
    if anchor is None:
        return []
    start = anchor - dt.timedelta(days=ANOMALY_DAYS - 1)
    q = (select(an).where(an.c.date >= start, an.c.date <= anchor)
         .order_by(an.c.date.desc(), an.c.score.desc().nulls_last(), an.c.id.desc()).limit(ANOMALY_LIMIT))
    return [{"date": _as_date(r.date), "store_id": r.store_id, "item_id": r.item_id,
             "kind": r.kind or ("item" if r.item_id else "store_day"),
             "score": _num(r.score), "sales": _num(r.sales), "expected": _num(r.expected)}
            for r in conn.execute(q)]


@app.get("/metrics", response_model=S.MetricsResponse)
def metrics(engine: Engine = Depends(get_engine_dep), cfg: Config = Depends(get_config)) -> Response:
    def load() -> dict:
        mon, dr, pr = db.monitoring, db.drift, db.promotions
        with engine.connect() as conn:
            live_model = _live_model(conn)
            history = [{"date": _as_date(r.date), "wape_7d": _num(r.wape_7d),
                        "wape_28d": _num(r.wape_28d), "coverage_28d": _num(r.coverage_28d)}
                       for r in conn.execute(select(mon).order_by(mon.c.date))]
            latest = (select(dr.c.feature, func.max(dr.c.date).label("d"))
                      .group_by(dr.c.feature).subquery())
            drift_rows = [{"date": _as_date(r.date), "feature": r.feature, "psi": _num(r.psi),
                           "status": r.status or "ok"}
                          for r in conn.execute(
                              select(dr).join(latest, and_(dr.c.feature == latest.c.feature,
                                                           dr.c.date == latest.c.d))
                              .order_by(dr.c.feature))]
            promotions = [{"created_at": r.created_at, "candidate_version": r.candidate_version,
                           "live_version": r.live_version, "promoted": _bool(r.promoted),
                           "reason": r.reason}
                          for r in conn.execute(select(pr).order_by(pr.c.created_at.desc(),
                                                                    pr.c.id.desc())
                                                .limit(PROMOTIONS_LIMIT))]
            latest_run = _as_date(conn.execute(select(func.max(db.forecasts.c.run_date))).scalar())
            latest_actual = _as_date(conn.execute(
                select(func.max(db.store_actuals.c.date))).scalar())
            anomalies = _anomalies(conn, latest_actual)

        live = None
        if history:
            last = history[-1]
            live = {k: last[k] for k in ("wape_7d", "wape_28d", "coverage_28d")}
        backtest = None
        if live_model is not None:
            backtest = {"wrmsse": _num(live_model.wrmsse),
                        "baseline_wrmsse": _num(live_model.baseline_wrmsse),
                        "wape": _num(live_model.wape), "baseline_wape": _num(live_model.baseline_wape),
                        "coverage": _num(live_model.coverage)}
        risk = None
        if live_model is not None:
            risk = {"pr_auc": _num(live_model.risk_pr_auc),
                    "baseline_pr_auc": _num(live_model.risk_baseline_pr_auc),
                    "recall_top50": _num(live_model.risk_recall_top50)}
            if all(v is None for v in risk.values()):
                risk = None
        return {
            "model_version": live_model.version if live_model else None,
            "trained_at": live_model.created_at if live_model else None,
            "backtest": backtest,
            "live": live,
            "history": history,
            "drift": drift_rows,
            "alerts": _alerts(cfg, live, drift_rows, latest_run, latest_actual),
            "promotions": promotions,
            "anomalies": anomalies,
            "risk": risk,
        }

    return _cached_json(_key(engine, "metrics"), load, S.MetricsResponse)
