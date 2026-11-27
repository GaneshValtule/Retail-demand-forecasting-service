"""Forecast store schema (Postgres in production, SQLite in tests).

Written by the pipeline, read by the API. This module is the single source of
truth for table names and columns.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd
from sqlalchemy import (Boolean, Column, Date, DateTime, Float, Integer, MetaData, String,
                        Table, Text, create_engine, delete, inspect)
from sqlalchemy.engine import Engine

metadata = MetaData()

items = Table(
    "items", metadata,
    Column("store_id", String(16), primary_key=True),
    Column("item_id", String(32), primary_key=True),
    Column("dept_id", String(32), nullable=False),
    Column("cat_id", String(32), nullable=False),
    Column("state_id", String(8), nullable=False),
    Column("segment", String(32)),                   # K-means demand segment (ml/segmentation.py)
)

# Item-level actual sales, pruned to the last `mlops.db_history_days` days.
actuals = Table(
    "actuals", metadata,
    Column("store_id", String(16), primary_key=True),
    Column("item_id", String(32), primary_key=True),
    Column("date", Date, primary_key=True),
    Column("sales", Float, nullable=False),
)

# Store-total actual sales, full history (small).
store_actuals = Table(
    "store_actuals", metadata,
    Column("store_id", String(16), primary_key=True),
    Column("date", Date, primary_key=True),
    Column("sales", Float, nullable=False),
)

# One row per (forecast run, item, target date). Recent runs only.
forecasts = Table(
    "forecasts", metadata,
    Column("run_date", Date, primary_key=True),      # last day of data the run used
    Column("store_id", String(16), primary_key=True),
    Column("item_id", String(32), primary_key=True),
    Column("date", Date, primary_key=True),          # target date
    Column("horizon", Integer, nullable=False),      # 1..28
    Column("q10", Float), Column("q50", Float), Column("q90", Float), Column("point", Float),
    Column("model_version", String(16)),
)

recommendations = Table(
    "recommendations", metadata,
    Column("run_date", Date, primary_key=True),
    Column("store_id", String(16), primary_key=True),
    Column("item_id", String(32), primary_key=True),
    Column("dept_id", String(32)), Column("cat_id", String(32)),
    Column("on_hand", Float), Column("on_order", Float),
    Column("demand_q90", Float),                     # sum of q90 over lead time + review period
    Column("demand_q90_lead", Float),                # sum of q90 over lead time (stockout flag)
    Column("order_qty", Float),
    Column("stockout_flag", Boolean),
    Column("is_review_day", Boolean),                # orders are actually placed on review days
    Column("stockout_prob", Float),                  # classifier P(stock hits zero within 7 days)
    Column("segment", String(32)),
)

# Per day and store: errors of the horizon-1 forecast once actuals arrive.
daily_error = Table(
    "daily_error", metadata,
    Column("date", Date, primary_key=True),
    Column("store_id", String(16), primary_key=True),
    Column("abs_error", Float), Column("actual", Float),
    Column("n", Integer), Column("n_covered", Integer),
    Column("model_version", String(16)),
)

monitoring = Table(
    "monitoring", metadata,
    Column("date", Date, primary_key=True),
    Column("wape_7d", Float), Column("wape_28d", Float), Column("coverage_28d", Float),
    Column("model_version", String(16)),
)

drift = Table(
    "drift", metadata,
    Column("date", Date, primary_key=True),
    Column("feature", String(32), primary_key=True),   # "sales" | "price"
    Column("psi", Float),
    Column("status", String(16)),                       # "ok" | "warning" | "critical"
)

model_versions = Table(
    "model_versions", metadata,
    Column("version", String(16), primary_key=True),
    Column("created_at", DateTime),
    Column("cutoff_date", Date),
    Column("wrmsse", Float), Column("baseline_wrmsse", Float),
    Column("wape", Float), Column("baseline_wape", Float),
    Column("coverage", Float),
    Column("mlflow_run_id", String(64)), Column("git_commit", String(64)),
    Column("is_live", Boolean, default=False),
    # Stockout-risk classifier trained alongside this forecast model (ml/stockout.py).
    Column("risk_pr_auc", Float), Column("risk_baseline_pr_auc", Float),
    Column("risk_recall_top50", Float),
    Column("tuned", Boolean),                        # params came from Optuna tuning
)

# Isolation Forest flags on each day's load (ml/anomaly.py). item_id NULL = whole store-day.
anomalies = Table(
    "anomalies", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("date", Date, nullable=False),
    Column("store_id", String(16), nullable=False),
    Column("item_id", String(32)),
    Column("kind", String(16)),                      # "item" | "store_day"
    Column("score", Float),                          # higher = more unusual
    Column("sales", Float), Column("expected", Float),
    Column("excluded_from_training", Boolean),
)

promotions = Table(
    "promotions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime),
    Column("candidate_version", String(16)),
    Column("live_version", String(16)),
    Column("promoted", Boolean),
    Column("reason", Text),
    Column("candidate_wrmsse", Float), Column("live_wrmsse", Float),
    Column("candidate_coverage", Float),
)

data_quality = Table(
    "data_quality", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("created_at", DateTime),
    Column("file", String(64)),
    Column("d", Integer),
    Column("ok", Boolean),
    Column("errors", Text),
)

pipeline_runs = Table(
    "pipeline_runs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("started_at", DateTime), Column("finished_at", DateTime),
    Column("day", Date), Column("status", String(16)), Column("message", Text),
)


@lru_cache(maxsize=8)
def get_engine(url: str) -> Engine:
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    else:
        # The API serves sync endpoints from a 40-thread pool per worker; the default
        # 5 + 10 connections made requests queue (and time out -> 503) under load.
        kwargs.update(pool_size=10, max_overflow=20, pool_timeout=30, pool_recycle=1800)
    return create_engine(url, **kwargs)


def init_db(engine: Engine) -> None:
    """Create missing tables, then add missing nullable columns (additive migration).

    ``create_all`` never alters an existing table, so a database created by an
    older release (e.g. before the v2 ``segment`` / ``stockout_prob`` / ``risk_*``
    columns) would make every query that selects them fail. Concurrent callers
    (api ``init-db`` while the scheduler bootstraps) are tolerated.
    """
    try:
        metadata.create_all(engine)
    except Exception:  # noqa: BLE001 - lost a CREATE TABLE race with another process
        metadata.create_all(engine)
    _add_missing_columns(engine)


def _add_missing_columns(engine: Engine) -> None:
    insp = inspect(engine)
    for table in metadata.sorted_tables:
        if not insp.has_table(table.name):
            continue
        have = {c["name"] for c in insp.get_columns(table.name)}
        for col in table.columns:
            if col.name in have or col.primary_key or not col.nullable:
                continue
            ddl = col.type.compile(dialect=engine.dialect)
            try:
                with engine.begin() as conn:
                    conn.exec_driver_sql(f"ALTER TABLE {table.name} ADD COLUMN {col.name} {ddl}")
            except Exception:  # noqa: BLE001 - another process added it first
                if col.name not in {c["name"] for c in inspect(engine).get_columns(table.name)}:
                    raise


def has_schema(engine: Engine) -> bool:
    return inspect(engine).has_table("forecasts")


def replace_rows(engine: Engine, table: Table, df: pd.DataFrame, where: dict | None = None,
                 chunksize: int = 5000) -> None:
    """Delete rows matching ``where`` (column -> value or list of values), then insert ``df``.

    Runs in one transaction so readers never see a half-written run.
    """
    with engine.begin() as conn:
        if where:
            stmt = delete(table)
            for col, val in where.items():
                c = table.c[col]
                stmt = stmt.where(c.in_(val) if isinstance(val, (list, tuple, set)) else c == val)
            conn.execute(stmt)
        if df is not None and len(df):
            records = df.to_dict(orient="records")
            for i in range(0, len(records), chunksize):
                conn.execute(table.insert(), records[i:i + chunksize])
