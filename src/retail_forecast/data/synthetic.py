"""Generate a small dataset in the exact M5 file format.

Used by tests, CI and the local demo so the whole pipeline runs without the
Kaggle download. Patterns mimic M5: weekly seasonality, price elasticity,
events, SNAP days, intermittent demand and products launched mid-history.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STATES = {"CA": ["CA_1", "CA_2"], "TX": ["TX_1"], "WI": ["WI_1"]}
CATS = {"FOODS": 2, "HOBBIES": 1, "HOUSEHOLD": 2}
EVENTS = [("SuperBowl", "Sporting", 8), ("ValentinesDay", "Cultural", 16),
          ("Easter", "Cultural", 85), ("IndependenceDay", "National", 157),
          ("Thanksgiving", "National", 300), ("Christmas", "National", 331)]


def make_calendar(n_days: int, start: str = "2011-01-29") -> pd.DataFrame:
    dates = pd.date_range(start, periods=n_days, freq="D")
    cal = pd.DataFrame({"date": dates.strftime("%Y-%m-%d")})
    # M5: wday 1 = Saturday ... 7 = Friday; weeks start on Saturday.
    wday = ((dates.day_of_week + 2) % 7) + 1
    cal["wm_yr_wk"] = 11101 + np.arange(n_days) // 7
    cal["weekday"] = dates.day_name()
    cal["wday"] = wday
    cal["month"] = dates.month
    cal["year"] = dates.year
    cal["d"] = [f"d_{i}" for i in range(1, n_days + 1)]
    cal["event_name_1"] = None
    cal["event_type_1"] = None
    cal["event_name_2"] = None
    cal["event_type_2"] = None
    for name, etype, offset in EVENTS:  # same day-of-year offset each year from start
        for year_start in range(0, n_days, 365):
            i = year_start + offset
            if i < n_days:
                cal.loc[i, "event_name_1"] = name
                cal.loc[i, "event_type_1"] = etype
    dom = dates.day
    cal["snap_CA"] = ((dom >= 1) & (dom <= 10)).astype(int)
    cal["snap_TX"] = (np.isin(dom, [1, 3, 5, 6, 7, 9, 11, 12, 13, 15])).astype(int)
    cal["snap_WI"] = (np.isin(dom, [2, 3, 5, 6, 8, 9, 11, 12, 14, 15])).astype(int)
    return cal


def generate(out_dir: str | Path, n_days: int = 900, items_per_dept: int = 8,
             stores: list[str] | None = None, seed: int = 0) -> Path:
    """Write sales_train_evaluation.csv, sell_prices.csv, calendar.csv to ``out_dir``.

    The calendar extends 28 days past the last sales day, like the real files.
    """
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cal = make_calendar(n_days + 28)
    store_state = [(s, st) for st, ss in STATES.items() for s in ss]
    if stores:
        store_state = [(s, st) for s, st in store_state if s in stores]

    items = []
    for cat, n_dept in CATS.items():
        for dep in range(1, n_dept + 1):
            for k in range(1, items_per_dept + 1):
                items.append((f"{cat}_{dep}_{k:03d}", f"{cat}_{dep}", cat))

    wday = cal["wday"].to_numpy()[:n_days]
    week_effect = np.array([1.25, 1.2, 0.95, 0.9, 0.9, 0.95, 1.1])[wday - 1]
    has_event = cal["event_name_1"].notna().to_numpy()[:n_days]
    t = np.arange(n_days)
    yearly = 1 + 0.15 * np.sin(2 * np.pi * t / 365.25)
    n_weeks = cal["wm_yr_wk"].nunique()

    n_series = len(items) * len(store_state)
    sales = np.zeros((n_series, n_days), dtype=np.int32)
    id_rows, price_parts = [], []
    for item_id, dept_id, cat_id in items:
        base_price = float(rng.choice([1.0, 2.5, 4.0, 8.0, 15.0])) * rng.uniform(0.8, 1.2)
        base_rate = rng.lognormal(mean=0.0, sigma=1.0) * (2.0 if cat_id == "FOODS" else 0.7)
        launch = int(rng.integers(0, n_days // 2)) if rng.random() < 0.25 else 0
        elasticity = rng.uniform(1.0, 2.5)
        snap_sens = 0.25 if cat_id == "FOODS" else 0.02
        trend = rng.uniform(-0.3, 0.4)
        # weekly prices with occasional temporary discounts
        wk_price = np.full(n_weeks, base_price)
        promo = rng.random(n_weeks) < 0.08
        wk_price[promo] *= rng.uniform(0.7, 0.9, promo.sum())
        wk_price = np.round(wk_price, 2)
        for store_id, state_id in store_state:
            store_mult = rng.uniform(0.6, 1.4)
            day_price = wk_price[np.arange(n_days) // 7]
            snap = cal[f"snap_{state_id}"].to_numpy()[:n_days]
            rate = (base_rate * store_mult * week_effect * yearly
                    * (1 + trend * t / n_days)
                    * (day_price / base_price) ** (-elasticity)
                    * (1 + snap_sens * snap) * np.where(has_event, 1.3, 1.0))
            y = rng.poisson(np.clip(rate, 0, None))
            y[:launch] = 0
            sales[len(id_rows)] = y
            id_rows.append((f"{item_id}_{store_id}_evaluation", item_id, dept_id, cat_id,
                            store_id, state_id))
            weeks = np.arange(launch // 7, n_weeks)
            price_parts.append(pd.DataFrame({"store_id": store_id, "item_id": item_id,
                                             "wm_yr_wk": 11101 + weeks, "sell_price": wk_price[weeks]}))

    id_cols = ["id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]
    wide = pd.concat([pd.DataFrame(id_rows, columns=id_cols),
                      pd.DataFrame(sales, columns=[f"d_{i}" for i in range(1, n_days + 1)])], axis=1)
    wide.to_csv(out / "sales_train_evaluation.csv", index=False)
    pd.concat(price_parts, ignore_index=True).to_csv(out / "sell_prices.csv", index=False)
    cal.to_csv(out / "calendar.csv", index=False)
    return out
