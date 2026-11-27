"""API tests: contract shapes and values against a small seeded SQLite DB."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine

from retail_forecast import db
from retail_forecast.api import main
from retail_forecast.config import load_config

LAST = dt.date(2016, 4, 24)          # latest actual and latest CA_1 run
PREV = LAST - dt.timedelta(days=1)   # older run
H = 28
CA_ITEMS = [("FOODS_1_001", "FOODS_1", "FOODS"), ("FOODS_1_002", "FOODS_1", "FOODS"),
            ("HOBBIES_1_001", "HOBBIES_1", "HOBBIES")]
TX_ITEMS = [("FOODS_1_001", "FOODS_1", "FOODS"), ("HOUSEHOLD_1_001", "HOUSEHOLD_1", "HOUSEHOLD")]
CA_SEGMENTS = {"FOODS_1_001": "smooth", "FOODS_1_002": None, "HOBBIES_1_001": "intermittent"}


def _days(end: dt.date, n: int) -> list[dt.date]:
    return [end - dt.timedelta(days=n - 1 - i) for i in range(n)]


def _forecast_rows(run: dt.date, store: str, item: str, q50: float, version: str) -> list[dict]:
    return [{"run_date": run, "store_id": store, "item_id": item,
             "date": run + dt.timedelta(days=h), "horizon": h,
             "q10": q50 * 0.5, "q50": q50, "q90": q50 * 2, "point": q50 + 0.1,
             "model_version": version} for h in range(1, H + 1)]


def _rec(run, store, item, dept, cat, on_hand, flag, prob=None, segment=None):
    return {"run_date": run, "store_id": store, "item_id": item, "dept_id": dept, "cat_id": cat,
            "on_hand": on_hand, "on_order": 2.0, "demand_q90": 10.0, "demand_q90_lead": 4.0,
            "order_qty": max(0.0, 10.0 - on_hand - 2.0), "stockout_flag": flag,
            "is_review_day": True, "stockout_prob": prob, "segment": segment}


def seed(engine) -> None:
    db.init_db(engine)
    put = lambda table, rows: db.replace_rows(engine, table, pd.DataFrame(rows))  # noqa: E731

    put(db.items, [{"store_id": "CA_1", "item_id": i, "dept_id": d, "cat_id": c, "state_id": "CA",
                    "segment": CA_SEGMENTS[i]} for i, d, c in CA_ITEMS] +
                  [{"store_id": "TX_1", "item_id": i, "dept_id": d, "cat_id": c, "state_id": "TX",
                    "segment": None} for i, d, c in TX_ITEMS])
    days = _days(LAST, 120)
    put(db.actuals, [{"store_id": "CA_1", "item_id": i, "date": d, "sales": float(k % 5)}
                     for i, _, _ in CA_ITEMS for k, d in enumerate(days)])
    put(db.store_actuals, [{"store_id": s, "date": d, "sales": float(100 + k)}
                           for s in ("CA_1", "TX_1") for k, d in enumerate(days)])

    rows = []
    for n, (item, _, _) in enumerate(CA_ITEMS):
        rows += _forecast_rows(PREV, "CA_1", item, 100.0, "v0001")         # older run: ignored
        rows += _forecast_rows(LAST, "CA_1", item, float(n + 1), "v0002")  # latest run
    rows += _forecast_rows(PREV, "TX_1", "FOODS_1_001", 3.0, "v0001")    # TX_1 latest is PREV
    put(db.forecasts, rows)

    put(db.recommendations, [
        _rec(PREV, "CA_1", "FOODS_1_001", "FOODS_1", "FOODS", 99.0, False, 0.99),
        _rec(LAST, "CA_1", "FOODS_1_001", "FOODS_1", "FOODS", 1.0, True, 0.5, "smooth"),
        # null probability; segment only on the recommendation row (items.segment is null)
        _rec(LAST, "CA_1", "FOODS_1_002", "FOODS_1", "FOODS", 5.0, False, None, "lumpy"),
        _rec(LAST, "CA_1", "HOBBIES_1_001", "HOBBIES_1", "HOBBIES", 0.0, True, 0.2, "intermittent"),
    ])
    put(db.monitoring, [
        {"date": LAST - dt.timedelta(days=2), "wape_7d": 0.40, "wape_28d": 0.45,
         "coverage_28d": 0.80, "model_version": "v0002"},
        {"date": LAST, "wape_7d": 0.70, "wape_28d": 0.95, "coverage_28d": 0.78,
         "model_version": "v0002"},
        {"date": LAST - dt.timedelta(days=1), "wape_7d": 0.50, "wape_28d": 0.55,
         "coverage_28d": 0.79, "model_version": "v0002"},
    ])
    put(db.drift, [
        {"date": PREV, "feature": "sales", "psi": 0.50, "status": "critical"},
        {"date": LAST, "feature": "sales", "psi": 0.05, "status": "ok"},
        {"date": LAST, "feature": "price", "psi": 0.30, "status": "critical"},
    ])
    put(db.model_versions, [
        {"version": "v0001", "created_at": dt.datetime(2016, 3, 1, 6), "cutoff_date": PREV,
         "wrmsse": 0.9, "baseline_wrmsse": 1.0, "wape": 0.6, "baseline_wape": 0.7,
         "coverage": 0.7, "mlflow_run_id": None, "git_commit": None, "is_live": False,
         "risk_pr_auc": 0.1, "risk_baseline_pr_auc": 0.1, "risk_recall_top50": 0.1, "tuned": False},
        {"version": "v0002", "created_at": dt.datetime(2016, 4, 20, 6, 30), "cutoff_date": PREV,
         "wrmsse": 0.62, "baseline_wrmsse": 0.84, "wape": 0.51, "baseline_wape": 0.66,
         "coverage": 0.79, "mlflow_run_id": "abc", "git_commit": "deadbeef", "is_live": True,
         "risk_pr_auc": 0.41, "risk_baseline_pr_auc": 0.27, "risk_recall_top50": 0.62, "tuned": True},
    ])
    put(db.promotions, [
        {"created_at": dt.datetime(2016, 1, 1) + dt.timedelta(days=k), "candidate_version": f"c{k}",
         "live_version": "v0001", "promoted": k % 2 == 0, "reason": f"reason {k}",
         "candidate_wrmsse": 0.6, "live_wrmsse": 0.7, "candidate_coverage": 0.8}
        for k in range(25)])
    put(db.anomalies, [
        {"date": LAST - dt.timedelta(days=10), "store_id": "CA_1", "item_id": "FOODS_1_001",
         "kind": "item", "score": 0.95, "sales": 40.0, "expected": 3.0,
         "excluded_from_training": True},
        {"date": LAST, "store_id": "CA_1", "item_id": None, "kind": "store_day", "score": 0.7,
         "sales": 900.0, "expected": 2100.0, "excluded_from_training": False},
        {"date": LAST, "store_id": "TX_1", "item_id": "FOODS_1_001", "kind": "item", "score": 0.8,
         "sales": 0.0, "expected": None, "excluded_from_training": False},
        # outside the 30-day window ending at the latest actual
        {"date": LAST - dt.timedelta(days=30), "store_id": "CA_1", "item_id": "FOODS_1_002",
         "kind": "item", "score": 0.99, "sales": 50.0, "expected": 2.0,
         "excluded_from_training": True},
    ])


def _client(engine) -> TestClient:
    main.cache.clear()
    main.app.dependency_overrides[main.get_engine_dep] = lambda: engine
    return TestClient(main.app)


@pytest.fixture
def engine(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'api.db').as_posix()}")
    seed(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def client(engine):
    c = _client(engine)
    yield c
    main.app.dependency_overrides.clear()
    main.cache.clear()


@pytest.fixture
def empty_client(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'empty.db').as_posix()}")
    db.init_db(eng)
    c = _client(eng)
    yield c
    main.app.dependency_overrides.clear()
    main.cache.clear()
    eng.dispose()


# --------------------------------------------------------------------------- happy path

def test_stores(client):
    r = client.get("/stores")
    assert r.status_code == 200
    assert r.json() == [{"store_id": "CA_1", "state_id": "CA", "n_items": 3},
                        {"store_id": "TX_1", "state_id": "TX", "n_items": 2}]


def test_items(client):
    body = client.get("/items", params={"store": "CA_1"}).json()
    assert set(body) == {"store_id", "run_date", "items"}
    assert body["store_id"] == "CA_1" and body["run_date"] == LAST.isoformat()
    by_id = {i["item_id"]: i for i in body["items"]}
    assert list(by_id) == ["FOODS_1_001", "FOODS_1_002", "HOBBIES_1_001"]
    first = by_id["FOODS_1_001"]
    assert set(first) == {"item_id", "dept_id", "cat_id", "on_hand", "forecast_28d", "stockout_flag",
                          "stockout_prob", "segment", "trend_8w"}
    # latest run only: q50 = n+1 for 28 days (older run had 100)
    assert first["forecast_28d"] == pytest.approx(28.0)
    assert by_id["HOBBIES_1_001"]["forecast_28d"] == pytest.approx(84.0)
    assert first["on_hand"] == 1.0 and first["stockout_flag"] is True
    assert by_id["FOODS_1_002"]["stockout_flag"] is False
    assert first["dept_id"] == "FOODS_1" and first["cat_id"] == "FOODS"
    assert first["stockout_prob"] == 0.5 and first["segment"] == "smooth"
    # null probability stays null; segment falls back to the recommendation row
    assert by_id["FOODS_1_002"]["stockout_prob"] is None
    assert by_id["FOODS_1_002"]["segment"] == "lumpy"


def test_items_trend_8w(client):
    # seeded sales on day index k (0..119, k=119 is LAST) are k % 5
    def week(w_ago: int) -> float:
        hi = 119 - 7 * w_ago
        return float(sum(k % 5 for k in range(hi - 6, hi + 1)))

    expected = [week(w) for w in range(7, -1, -1)]          # oldest first
    assert expected[-1] == 17.0 and expected[0] == 14.0       # k=113..119 and k=64..70
    body = client.get("/items", params={"store": "CA_1"}).json()
    for item in body["items"]:
        assert item["trend_8w"] == expected
    # TX_1 has no item-level actuals
    tx = client.get("/items", params={"store": "TX_1"}).json()
    assert all(i["trend_8w"] == [] for i in tx["items"])


def test_items_trend_8w_anchors_on_item_actuals_when_store_totals_run_ahead(engine):
    """store_actuals 3 days ahead of item actuals: weeks still end at max(actuals.date)."""
    db.replace_rows(engine, db.store_actuals, pd.DataFrame(
        [{"store_id": "CA_1", "date": LAST + dt.timedelta(days=k), "sales": 1.0}
         for k in range(1, 4)]))
    client = _client(engine)
    try:
        items = client.get("/items", params={"store": "CA_1"}).json()["items"]
    finally:
        main.app.dependency_overrides.clear()
    assert items[0]["trend_8w"][-1] == 17.0 and items[0]["trend_8w"][0] == 14.0


def test_items_trend_8w_partial_history(engine):
    """Item with actuals only in the newest week; another with none in the window → zeros."""
    db.replace_rows(engine, db.actuals, pd.DataFrame(
        [{"store_id": "TX_1", "item_id": "FOODS_1_001", "date": LAST - dt.timedelta(days=d),
          "sales": 2.0} for d in range(3)] +
        [{"store_id": "TX_1", "item_id": "HOUSEHOLD_1_001", "date": LAST - dt.timedelta(days=90),
          "sales": 5.0}]))
    client = _client(engine)
    try:
        by_id = {i["item_id"]: i for i in
                 client.get("/items", params={"store": "TX_1"}).json()["items"]}
    finally:
        main.app.dependency_overrides.clear()
    assert by_id["FOODS_1_001"]["trend_8w"] == [0.0] * 7 + [6.0]
    assert by_id["HOUSEHOLD_1_001"]["trend_8w"] == [0.0] * 8


def test_items_latest_run_is_per_store(client):
    body = client.get("/items", params={"store": "TX_1"}).json()
    assert body["run_date"] == PREV.isoformat()
    by_id = {i["item_id"]: i for i in body["items"]}
    assert by_id["FOODS_1_001"]["forecast_28d"] == pytest.approx(84.0)
    assert by_id["HOUSEHOLD_1_001"] == {"item_id": "HOUSEHOLD_1_001", "dept_id": "HOUSEHOLD_1",
                                        "cat_id": "HOUSEHOLD", "on_hand": 0.0,
                                        "forecast_28d": 0.0, "stockout_flag": False,
                                        "stockout_prob": None, "segment": None,
                                        "trend_8w": []}


def test_forecast(client):
    r = client.get("/forecast", params={"store": "CA_1", "item": "FOODS_1_002"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"store_id", "item_id", "run_date", "segment", "model_version", "history",
                         "forecast", "recommendation"}
    assert body["run_date"] == LAST.isoformat() and body["model_version"] == "v0002"
    assert body["segment"] == "lumpy"
    hist = body["history"]
    assert len(hist) == 90
    assert hist[-1]["date"] == LAST.isoformat()
    assert hist[0]["date"] == (LAST - dt.timedelta(days=89)).isoformat()
    assert set(hist[0]) == {"date", "sales"}
    fc = body["forecast"]
    assert len(fc) == H
    assert fc[0] == {"date": (LAST + dt.timedelta(days=1)).isoformat(),
                     "q10": 1.0, "q50": 2.0, "q90": 4.0, "point": pytest.approx(2.1)}
    assert [p["date"] for p in fc] == sorted(p["date"] for p in fc)
    assert body["recommendation"] == {"on_hand": 5.0, "on_order": 2.0, "demand_q90": 10.0,
                                      "order_qty": 3.0, "stockout_flag": False,
                                      "stockout_prob": None}
    other = client.get("/forecast", params={"store": "CA_1", "item": "HOBBIES_1_001"}).json()
    assert other["segment"] == "intermittent"
    assert other["recommendation"]["stockout_prob"] == 0.2


def test_forecast_item_without_data(client):
    body = client.get("/forecast", params={"store": "TX_1", "item": "HOUSEHOLD_1_001"}).json()
    assert body["history"] == [] and body["forecast"] == []
    assert body["recommendation"] is None and body["run_date"] == PREV.isoformat()
    assert body["segment"] is None


def test_recommendations(client):
    body = client.get("/recommendations", params={"store": "CA_1"}).json()
    assert set(body) == {"store_id", "run_date", "lead_time_days", "review_days", "items"}
    assert body["run_date"] == LAST.isoformat()
    assert body["lead_time_days"] == 3 and body["review_days"] == 7
    # stockout_prob desc, nulls last
    assert [i["item_id"] for i in body["items"]] == ["FOODS_1_001", "HOBBIES_1_001", "FOODS_1_002"]
    assert body["items"][0] == {"item_id": "FOODS_1_001", "dept_id": "FOODS_1", "cat_id": "FOODS",
                                "segment": "smooth", "on_hand": 1.0, "on_order": 2.0,
                                "demand_q90": 10.0, "order_qty": 7.0, "stockout_flag": True,
                                "stockout_prob": 0.5}
    assert body["items"][2]["stockout_prob"] is None and body["items"][2]["segment"] == "lumpy"


def test_recommendation_sort_ties_on_order_qty():
    rows = [{"item_id": "a", "stockout_prob": None, "order_qty": 50.0},
            {"item_id": "b", "stockout_prob": 0.3, "order_qty": 1.0},
            {"item_id": "c", "stockout_prob": 0.3, "order_qty": 9.0},
            {"item_id": "d", "stockout_prob": 0.8, "order_qty": 0.0},
            {"item_id": "e", "stockout_prob": None, "order_qty": 70.0}]
    assert [r["item_id"] for r in sorted(rows, key=main._risk_order)] == ["d", "c", "b", "e", "a"]


def test_overview(client):
    body = client.get("/overview", params={"store": "CA_1"}).json()
    assert set(body) == {"store_id", "run_date", "n_items", "n_at_risk", "n_high_risk", "series"}
    assert body["run_date"] == LAST.isoformat()
    assert body["n_items"] == 3 and body["n_at_risk"] == 2
    assert body["n_high_risk"] == 1           # 0.5 counts (>= threshold); 0.2 and null do not
    series = body["series"]
    assert len(series) == 90 + H
    assert [p["date"] for p in series] == sorted(p["date"] for p in series)
    actual = series[89]
    assert actual["date"] == LAST.isoformat() and actual["actual"] == 219.0
    assert actual["q50"] is None
    fc = series[90]
    assert fc["date"] == (LAST + dt.timedelta(days=1)).isoformat()
    assert fc["actual"] is None
    # store sums of latest run: q50 = 1 + 2 + 3
    assert fc["q50"] == pytest.approx(6.0) and fc["q10"] == pytest.approx(3.0)
    assert fc["q90"] == pytest.approx(12.0)


def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    m = r.json()
    assert set(m) == {"model_version", "trained_at", "backtest", "live", "history", "drift",
                      "alerts", "promotions", "anomalies", "risk"}
    assert m["model_version"] == "v0002"
    assert m["trained_at"].startswith("2016-04-20T06:30")
    assert m["backtest"] == {"wrmsse": 0.62, "baseline_wrmsse": 0.84, "wape": 0.51,
                             "baseline_wape": 0.66, "coverage": 0.79}
    assert m["risk"] == {"pr_auc": 0.41, "baseline_pr_auc": 0.27, "recall_top50": 0.62}
    assert m["live"] == {"wape_7d": 0.70, "wape_28d": 0.95, "coverage_28d": 0.78}
    assert [h["date"] for h in m["history"]] == [(LAST - dt.timedelta(days=k)).isoformat()
                                                 for k in (2, 1, 0)]
    assert set(m["history"][0]) == {"date", "wape_7d", "wape_28d", "coverage_28d"}
    drift = {d["feature"]: d for d in m["drift"]}
    assert set(drift) == {"sales", "price"}
    assert drift["sales"] == {"date": LAST.isoformat(), "feature": "sales", "psi": 0.05,
                              "status": "ok"}
    levels = sorted((a["level"], a["message"].split(" ")[0]) for a in m["alerts"])
    # WAPE 0.95 >= warning 0.90 (config); price PSI 0.30 >= critical 0.25; sales latest PSI fine; run fresh
    assert levels == [("critical", "Drift"), ("warning", "Live")]
    assert "price" in [a for a in m["alerts"] if a["level"] == "critical"][0]["message"]
    promos = m["promotions"]
    assert len(promos) == 20
    assert promos[0]["candidate_version"] == "c24" and promos[-1]["candidate_version"] == "c5"
    assert set(promos[0]) == {"created_at", "candidate_version", "live_version", "promoted", "reason"}
    assert promos[0]["promoted"] is True
    # anomalies: newest first (score desc within a day), 30-day window drops the oldest row
    an = m["anomalies"]
    assert [(a["date"], a["store_id"], a["score"]) for a in an] == [
        (LAST.isoformat(), "TX_1", 0.8), (LAST.isoformat(), "CA_1", 0.7),
        ((LAST - dt.timedelta(days=10)).isoformat(), "CA_1", 0.95)]
    assert an[1] == {"date": LAST.isoformat(), "store_id": "CA_1", "item_id": None,
                     "kind": "store_day", "score": 0.7, "sales": 900.0, "expected": 2100.0}
    assert an[0]["expected"] is None


def test_metrics_anomaly_limit_and_missing_risk(engine):
    rows = [{"date": LAST - dt.timedelta(days=k % 30), "store_id": "CA_1", "item_id": f"X{k}",
             "kind": "item", "score": float(k), "sales": 1.0, "expected": 1.0,
             "excluded_from_training": False} for k in range(150)]
    db.replace_rows(engine, db.anomalies, pd.DataFrame(rows))
    with engine.begin() as conn:
        conn.execute(db.model_versions.update().values(
            risk_pr_auc=None, risk_baseline_pr_auc=None, risk_recall_top50=None))
    client = _client(engine)
    try:
        m = client.get("/metrics").json()
    finally:
        main.app.dependency_overrides.clear()
    assert len(m["anomalies"]) == 100
    dates = [a["date"] for a in m["anomalies"]]
    assert dates == sorted(dates, reverse=True) and dates[0] == LAST.isoformat()
    assert m["risk"] is None and m["backtest"] is not None


def test_metrics_stale_forecast_alert(engine):
    newer = [{"store_id": "CA_1", "date": LAST + dt.timedelta(days=k), "sales": 1.0}
             for k in range(1, 6)]
    db.replace_rows(engine, db.store_actuals, pd.DataFrame(newer))
    client = _client(engine)
    try:
        alerts = client.get("/metrics").json()["alerts"]
    finally:
        main.app.dependency_overrides.clear()
    stale = [a for a in alerts if a["message"].startswith("No forecast")]
    assert stale == [{"level": "critical",
                      "message": f"No forecast for 5 days: latest run {LAST}, "
                                 f"latest actuals {LAST + dt.timedelta(days=5)}"}]


def test_health_ok(client):
    assert client.get("/health").json() == {"status": "ok", "db": True, "model_version": "v0002"}


def test_cors_header(client):
    r = client.get("/stores", headers={"Origin": "http://example.com"})
    assert r.headers.get("access-control-allow-origin") == "*"


# --------------------------------------------------------------------------- errors

@pytest.mark.parametrize("path,params", [
    ("/items", {"store": "XX_9"}),
    ("/recommendations", {"store": "XX_9"}),
    ("/overview", {"store": "XX_9"}),
    ("/forecast", {"store": "XX_9", "item": "FOODS_1_001"}),
    ("/forecast", {"store": "CA_1", "item": "NOPE_1_001"}),
    ("/forecast", {"store": "CA_1", "item": "HOUSEHOLD_1_001"}),   # exists, but only in TX_1
])
def test_unknown_store_or_item_404(client, path, params):
    r = client.get(path, params=params)
    assert r.status_code == 404
    assert isinstance(r.json()["detail"], str)


@pytest.mark.parametrize("path,params", [
    ("/items", {}), ("/recommendations", {}), ("/overview", {}),
    ("/forecast", {"store": "CA_1"}), ("/forecast", {"item": "FOODS_1_001"}),
])
def test_missing_param_422(client, path, params):
    assert client.get(path, params=params).status_code == 422


# --------------------------------------------------------------------------- empty / broken DB

def test_empty_db(empty_client):
    c = empty_client
    assert c.get("/stores").json() == []
    m = c.get("/metrics")
    assert m.status_code == 200
    assert m.json() == {"model_version": None, "trained_at": None, "backtest": None, "live": None,
                        "history": [], "drift": [], "alerts": [], "promotions": [],
                        "anomalies": [], "risk": None}
    assert c.get("/health").json() == {"status": "ok", "db": True, "model_version": None}
    for path, params in [("/items", {"store": "CA_1"}), ("/overview", {"store": "CA_1"}),
                         ("/recommendations", {"store": "CA_1"}),
                         ("/forecast", {"store": "CA_1", "item": "X"})]:
        assert c.get(path, params=params).status_code == 404


def test_store_without_runs(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'items_only.db').as_posix()}")
    db.init_db(eng)
    db.replace_rows(eng, db.items, pd.DataFrame([{"store_id": "CA_1", "item_id": "A", "dept_id": "D",
                                                   "cat_id": "C", "state_id": "CA"}]))
    c = _client(eng)
    try:
        items = c.get("/items", params={"store": "CA_1"}).json()
        assert items == {"store_id": "CA_1", "run_date": None,
                         "items": [{"item_id": "A", "dept_id": "D", "cat_id": "C", "on_hand": 0.0,
                                    "forecast_28d": 0.0, "stockout_flag": False,
                                    "stockout_prob": None, "segment": None,
                                    "trend_8w": []}]}
        assert c.get("/overview", params={"store": "CA_1"}).json() == {
            "store_id": "CA_1", "run_date": None, "n_items": 1, "n_at_risk": None,
            "n_high_risk": None, "series": []}
        rec = c.get("/recommendations", params={"store": "CA_1"}).json()
        assert rec["run_date"] is None and rec["items"] == []
        fc = c.get("/forecast", params={"store": "CA_1", "item": "A"}).json()
        assert fc == {"store_id": "CA_1", "item_id": "A", "run_date": None, "segment": None,
                      "model_version": None, "history": [], "forecast": [],
                      "recommendation": None}
    finally:
        main.app.dependency_overrides.clear()
        eng.dispose()


def test_health_degraded_without_schema(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'noschema.db').as_posix()}")
    c = _client(eng)
    try:
        assert c.get("/health").json() == {"status": "degraded", "db": True, "model_version": None}
        assert c.get("/stores").status_code == 503
    finally:
        main.app.dependency_overrides.clear()


def test_health_degraded_when_db_unreachable(tmp_path):
    eng = create_engine(f"sqlite:///{(tmp_path / 'missing' / 'dir' / 'x.db').as_posix()}")
    c = _client(eng)
    try:
        r = c.get("/health")
        assert r.status_code == 200
        assert r.json() == {"status": "degraded", "db": False, "model_version": None}
        r = c.get("/items", params={"store": "CA_1"})
        assert r.status_code == 503 and "detail" in r.json()
    finally:
        main.app.dependency_overrides.clear()


def test_engine_from_database_url_env(tmp_path, monkeypatch):
    """Without overrides the app builds its engine lazily from DATABASE_URL."""
    url = f"sqlite:///{(tmp_path / 'env.db').as_posix()}"
    seed(db.get_engine(url))
    monkeypatch.setenv("DATABASE_URL", url)
    main.get_config.cache_clear()
    main.cache.clear()
    main.app.dependency_overrides.clear()
    try:
        assert load_config().database_url == url
        assert len(TestClient(main.app).get("/stores").json()) == 2
    finally:
        main.get_config.cache_clear()
        main.cache.clear()


def test_cache_serves_stale_value_on_db_error():
    from sqlalchemy.exc import OperationalError
    c = main.TTLCache(ttl=0.0, stale_ttl=60.0)
    key = ("json", "url", "recommendations", "CA_1")
    assert c.get_or_set(key, lambda: {"v": 1}) == {"v": 1}

    def boom():
        raise OperationalError("SELECT 1", {}, Exception("server closed the connection"))
    assert c.get_or_set(key, boom) == {"v": 1}          # expired, DB down -> last good value
    with pytest.raises(OperationalError):               # nothing cached -> error (503 upstream)
        c.get_or_set(("json", "url", "other"), boom)


def test_cache_single_flight():
    import threading
    import time as _t
    c = main.TTLCache(ttl=30.0)
    calls = []

    def slow():
        calls.append(1)
        _t.sleep(0.2)
        return 42
    threads = [threading.Thread(target=c.get_or_set, args=(("k",), slow)) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
