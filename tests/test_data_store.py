"""prepare / load_dataset round trip and Dataset helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retail_forecast.config import load_config
from retail_forecast.data import synthetic
from retail_forecast.data.dataset import ID_COLS, daily_price_matrix, sales_long_to_matrix
from retail_forecast.data.store import (SALES_FILE, load_dataset, load_state, load_static,
                                        prepare)

N_DAYS, HOLDOUT, N_SERIES = 700, 60, 40  # conftest: 2 stores x 5 depts x 4 items


def _raw_wide(cfg) -> pd.DataFrame:
    wide = pd.read_csv(cfg.paths.m5_dir / SALES_FILE)
    return wide[wide["store_id"].isin(cfg.stores)].sort_values("id").reset_index(drop=True)


def test_prepare_state_and_layout(prepared):
    state = load_state(prepared)
    assert state["history_end"] == N_DAYS - HOLDOUT
    assert state["last_day"] == N_DAYS
    assert state["last_released"] == state["last_ingested"] == N_DAYS - HOLDOUT
    p = prepared.paths
    assert (p.sales_dir / "base.parquet").exists()
    holdout = sorted(f.name for f in p.holdout.glob("*.csv"))
    assert holdout == [f"d_{d:04d}.csv" for d in range(N_DAYS - HOLDOUT + 1, N_DAYS + 1)]
    assert not list(p.feed_inbox.iterdir()) and not list(p.raw.iterdir())


def test_load_round_trip(prepared, ds, ds_full):
    wide = _raw_wide(prepared)
    truth = wide[[f"d_{d}" for d in range(1, N_DAYS + 1)]].to_numpy(dtype=np.float32)

    assert ds.sales.shape == (N_SERIES, N_DAYS - HOLDOUT)
    assert ds_full.sales.shape == (N_SERIES, N_DAYS)
    assert ds.sales.dtype == np.float32 and ds.prices.dtype == np.float32
    np.testing.assert_array_equal(ds.sales, truth[:, :N_DAYS - HOLDOUT])
    np.testing.assert_array_equal(ds_full.sales, truth)
    assert not np.isnan(ds_full.sales).any()

    assert list(ds.meta.columns) == ID_COLS
    assert ds.meta["id"].tolist() == wide["id"].tolist()
    assert ds.meta["id"].is_unique and set(ds.meta["store_id"]) == {"CA_1", "TX_1"}
    assert isinstance(ds.meta.index, pd.RangeIndex)

    # calendar covers the sales plus 28 future days, contiguous from d_1
    assert ds.calendar["d"].tolist() == list(range(1, N_DAYS + 29))
    assert ds.prices.shape == (N_SERIES, N_DAYS + 28)
    assert ds.date_of(1) == np.datetime64("2011-01-29")
    assert ds.day_of("2011-01-29") == 1 and ds.day_of(ds.date_of(500)) == 500


def test_holdout_csv_matches_truth(prepared, ds_full):
    d = N_DAYS - HOLDOUT + 1
    feed = pd.read_csv(prepared.paths.holdout / f"d_{d:04d}.csv", dtype={"id": str})
    assert list(feed.columns) == ID_COLS + ["d", "date", "sales"]
    assert (feed["d"] == d).all()
    assert (feed["date"] == pd.Timestamp(ds_full.date_of(d)).strftime("%Y-%m-%d")).all()
    assert feed["id"].tolist() == ds_full.meta["id"].tolist()
    np.testing.assert_array_equal(feed["sales"].to_numpy(), ds_full.sales[:, d - 1])
    assert pd.api.types.is_integer_dtype(feed["sales"])


def test_price_matrix_matches_weekly_prices(prepared, ds):
    _, cal, prices = load_static(prepared)
    raw = pd.read_csv(prepared.paths.m5_dir / "sell_prices.csv")
    r = raw.iloc[len(raw) // 2]
    row = ds.meta.index[(ds.meta["store_id"] == r["store_id"]) & (ds.meta["item_id"] == r["item_id"])][0]
    days = cal.index[cal["wm_yr_wk"] == r["wm_yr_wk"]].to_numpy()
    np.testing.assert_allclose(ds.prices[row, days], r["sell_price"], rtol=1e-6)
    # weeks without a price row are NaN (not on sale)
    priced = set(zip(prices["store_id"].astype(str), prices["item_id"].astype(str), prices["wm_yr_wk"]))
    week = cal["wm_yr_wk"].to_numpy()
    for i in range(0, N_SERIES, 7):
        s, it = ds.meta.loc[i, "store_id"], ds.meta.loc[i, "item_id"]
        has = np.array([(s, it, w) in priced for w in week])
        assert (~np.isnan(ds.prices[i]) == has).all()


def test_prepare_single_store_and_rerun_wipes_state(cfg):
    synthetic.generate(cfg.paths.m5_dir, n_days=120, items_per_dept=2, seed=3)
    one = load_config(overrides={"data": {"stores": ["TX_1"], "holdout_days": 10}})
    prepare(one)
    ds = load_dataset(one)
    assert set(ds.meta["store_id"]) == {"TX_1"} and ds.n_series == 10 and ds.last_day == 110
    (one.paths.feed_inbox / "junk.csv").write_text("x")
    one.paths.sales_dir.joinpath("d_0111.parquet").write_bytes(b"")
    prepare(one)  # starts clean
    assert not (one.paths.feed_inbox / "junk.csv").exists()
    assert load_dataset(one).last_day == 110


def test_prepare_all_stores(cfg):
    synthetic.generate(cfg.paths.m5_dir, n_days=80, items_per_dept=1, seed=1)
    allc = load_config(overrides={"data": {"stores": None, "holdout_days": 5}})
    prepare(allc)
    assert load_dataset(allc).n_series == 4 * 5


@pytest.mark.parametrize("holdout", [-1, 80, 200])
def test_prepare_rejects_bad_holdout(cfg, holdout):
    synthetic.generate(cfg.paths.m5_dir, n_days=80, items_per_dept=1, seed=1)
    bad = load_config(overrides={"data": {"stores": ["CA_1"], "holdout_days": holdout}})
    with pytest.raises(ValueError, match="holdout_days"):
        prepare(bad)


def test_prepare_errors(cfg):
    with pytest.raises(FileNotFoundError, match="synth"):
        prepare(cfg)
    synthetic.generate(cfg.paths.m5_dir, n_days=80, items_per_dept=1, seed=1)
    nostore = load_config(overrides={"data": {"stores": ["XX_9"], "holdout_days": 5}})
    with pytest.raises(ValueError, match="no series"):
        prepare(nostore)
    path = cfg.paths.m5_dir / SALES_FILE
    wide = pd.read_csv(path)
    wide.loc[0, "d_3"] = -1
    wide.to_csv(path, index=False)
    with pytest.raises(ValueError, match="negative"):
        prepare(cfg)
    wide.loc[0, "d_3"] = 0
    wide.drop(columns="d_40").to_csv(path, index=False)
    with pytest.raises(ValueError, match="contiguous"):
        prepare(cfg)


def test_load_dataset_detects_missing_day(prepared):
    # an ingested part beyond a gap: d_{h+2} exists, d_{h+1} does not
    h = load_state(prepared)["history_end"]
    feed = pd.read_csv(prepared.paths.holdout / f"d_{h + 2:04d}.csv", dtype={"id": str})
    from retail_forecast.data.store import append_day
    append_day(prepared, feed)
    with pytest.raises(ValueError, match=rf"days missing.*\[{h + 1}\]"):
        load_dataset(prepared)


def test_load_dataset_before_prepare(cfg):
    with pytest.raises(FileNotFoundError):
        load_dataset(cfg)


def test_dataset_truncate_subset(ds):
    t = ds.truncate(100)
    assert t.last_day == 100 and t.prices.shape == ds.prices.shape
    np.testing.assert_array_equal(t.sales, ds.sales[:, :100])
    with pytest.raises(ValueError):
        ds.truncate(ds.last_day + 1)
    with pytest.raises(ValueError):
        ds.truncate(0)
    mask = (ds.meta["store_id"] == "TX_1").to_numpy()
    sub = ds.subset(mask)
    assert sub.n_series == mask.sum() and set(sub.meta["store_id"]) == {"TX_1"}
    assert isinstance(sub.meta.index, pd.RangeIndex)
    np.testing.assert_array_equal(sub.sales, ds.sales[mask])
    with pytest.raises(KeyError):
        ds.day_of("1999-01-01")
    with pytest.raises(IndexError):
        ds.date_of(0)


def test_matrix_helpers_accept_string_and_categorical_ids():
    meta = pd.DataFrame({"id": ["a", "b"], "store_id": ["S", "S"], "item_id": ["i1", "i2"]})
    long = pd.DataFrame({"id": ["b", "a", "a"], "d": [1, 1, 3], "sales": [5.0, 1.0, 2.0]})
    want = np.array([[1, np.nan, 2], [5, np.nan, np.nan]], dtype=np.float32)
    np.testing.assert_array_equal(sales_long_to_matrix(meta, long, 3), want)
    np.testing.assert_array_equal(
        sales_long_to_matrix(meta, long.astype({"id": "category"}), 3), want)
    with pytest.raises(ValueError, match="missing from meta"):
        sales_long_to_matrix(meta, pd.DataFrame({"id": ["zz"], "d": [1], "sales": [1.0]}), 3)

    cal = pd.DataFrame({"wm_yr_wk": [7, 7, 8, 9]})
    prices = pd.DataFrame({"store_id": ["S", "S", "S", "X"], "item_id": ["i2", "i1", "i2", "i1"],
                           "wm_yr_wk": [8, 7, 99, 7], "sell_price": [3.0, 1.5, 9.0, 4.0]})
    for p in (prices, prices.astype({"store_id": "category", "item_id": "category"})):
        m = daily_price_matrix(meta, p, cal)
        np.testing.assert_array_equal(m, np.array([[1.5, 1.5, np.nan, np.nan],
                                                   [np.nan, np.nan, 3.0, np.nan]], dtype=np.float32))
