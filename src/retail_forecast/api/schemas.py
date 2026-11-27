"""Response models. Field names mirror docs/CONTRACTS.md and dashboard/src/api.ts."""
from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel


class Store(BaseModel):
    store_id: str
    state_id: str
    n_items: int


class ItemSummary(BaseModel):
    item_id: str
    dept_id: str
    cat_id: str
    on_hand: float
    forecast_28d: float
    stockout_flag: bool
    stockout_prob: float | None = None
    segment: str | None = None
    trend_8w: list[float] = []   # weekly unit sales, last 8 complete weeks, oldest first


class ItemsResponse(BaseModel):
    store_id: str
    run_date: dt.date | None
    items: list[ItemSummary]


class HistoryPoint(BaseModel):
    date: dt.date
    sales: float


class ForecastPoint(BaseModel):
    date: dt.date
    q10: float
    q50: float
    q90: float
    point: float


class ItemRecommendation(BaseModel):
    on_hand: float
    on_order: float
    demand_q90: float
    order_qty: float
    stockout_flag: bool
    stockout_prob: float | None = None


class ForecastResponse(BaseModel):
    store_id: str
    item_id: str
    run_date: dt.date | None
    segment: str | None = None
    model_version: str | None
    history: list[HistoryPoint]
    forecast: list[ForecastPoint]
    recommendation: ItemRecommendation | None


class RecommendationRow(BaseModel):
    item_id: str
    dept_id: str
    cat_id: str
    segment: str | None = None
    on_hand: float
    on_order: float
    demand_q90: float
    order_qty: float
    stockout_flag: bool
    stockout_prob: float | None = None


class RecommendationsResponse(BaseModel):
    store_id: str
    run_date: dt.date | None
    lead_time_days: int | None
    review_days: int | None
    items: list[RecommendationRow]


class OverviewPoint(BaseModel):
    date: dt.date
    actual: float | None
    q10: float | None
    q50: float | None
    q90: float | None


class OverviewResponse(BaseModel):
    store_id: str
    run_date: dt.date | None
    n_items: int | None
    n_at_risk: int | None
    n_high_risk: int | None = None
    series: list[OverviewPoint]


class Backtest(BaseModel):
    wrmsse: float | None
    baseline_wrmsse: float | None
    wape: float | None
    baseline_wape: float | None
    coverage: float | None


class LiveMetrics(BaseModel):
    wape_7d: float | None
    wape_28d: float | None
    coverage_28d: float | None


class MetricsHistoryPoint(BaseModel):
    date: dt.date
    wape_7d: float | None
    wape_28d: float | None
    coverage_28d: float | None


class DriftRow(BaseModel):
    date: dt.date
    feature: str
    psi: float | None
    status: str


class Alert(BaseModel):
    level: Literal["warning", "critical"]
    message: str


class Anomaly(BaseModel):
    date: dt.date
    store_id: str
    item_id: str | None
    kind: str
    score: float | None
    sales: float | None
    expected: float | None


class RiskMetrics(BaseModel):
    pr_auc: float | None
    baseline_pr_auc: float | None
    recall_top50: float | None


class Promotion(BaseModel):
    created_at: dt.datetime | None
    candidate_version: str | None
    live_version: str | None
    promoted: bool
    reason: str | None


class MetricsResponse(BaseModel):
    model_version: str | None
    trained_at: dt.datetime | None
    backtest: Backtest | None
    live: LiveMetrics | None
    history: list[MetricsHistoryPoint]
    drift: list[DriftRow]
    alerts: list[Alert]
    promotions: list[Promotion]
    anomalies: list[Anomaly] = []
    risk: RiskMetrics | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    db: bool
    model_version: str | None
