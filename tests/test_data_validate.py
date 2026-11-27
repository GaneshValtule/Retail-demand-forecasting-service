"""Each daily validation check rejects a bad day; a clean day passes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retail_forecast.data.dataset import daily_price_matrix
from retail_forecast.data.store import load_state, load_static
from retail_forecast.data.validate import validate_day


@pytest.fixture
def ctx(prepared):
    meta, cal, prices = load_static(prepared)
    d = load_state(prepared)["history_end"] + 1
    feed = pd.read_csv(prepared.paths.holdout / f"d_{d:04d}.csv", dtype={"id": str})
    return {"feed": feed, "d": d, "meta": meta, "calendar": cal,
            "price_matrix": daily_price_matrix(meta, prices, cal)}


def check(ctx, feed=None, expected=None, price_matrix=None):
    return validate_day(feed if feed is not None else ctx["feed"],
                        expected_day=expected if expected is not None else ctx["d"],
                        meta=ctx["meta"], calendar=ctx["calendar"],
                        price_matrix=price_matrix if price_matrix is not None else ctx["price_matrix"])


def assert_rejected(res, *needles):
    assert not res.ok
    text = " | ".join(res.errors)
    for n in needles:
        assert n in text, text


def test_valid_day_passes(ctx):
    res = check(ctx)
    assert res.ok and res.errors == []


def test_shuffled_rows_and_extra_columns_pass(ctx):
    feed = ctx["feed"].sample(frac=1, random_state=0).assign(extra=1)
    assert check(ctx, feed).ok


def test_missing_column(ctx):
    assert_rejected(check(ctx, ctx["feed"].drop(columns="sales")), "missing columns", "sales")


def test_non_numeric_sales(ctx):
    feed = ctx["feed"].astype({"sales": object})
    feed.loc[3, "sales"] = "lots"
    assert_rejected(check(ctx, feed), "not numeric", "lots")


def test_numeric_strings_are_accepted(ctx):
    assert check(ctx, ctx["feed"].astype({"sales": str})).ok


def test_bad_day_column(ctx):
    assert_rejected(check(ctx, ctx["feed"].assign(d=f"d_{ctx['d']}")), "integer day")


def test_wrong_day_is_gap(ctx):
    res = check(ctx, expected=ctx["d"] - 1)  # file is one day ahead of what we expect
    assert_rejected(res, f"expected d_{ctx['d'] - 1}", "missing date")


def test_already_loaded_day(ctx):
    assert_rejected(check(ctx, expected=ctx["d"] + 1), "already loaded")


def test_two_days_in_one_file(ctx):
    feed = ctx["feed"].copy()
    feed.loc[0, "d"] = ctx["d"] + 1
    assert_rejected(check(ctx, feed), "holds 2 days")


def test_date_does_not_match_calendar(ctx):
    assert_rejected(check(ctx, ctx["feed"].assign(date="2030-01-01")), "does not match calendar")


def test_missing_date(ctx):
    feed = ctx["feed"].copy()
    feed.loc[5, "date"] = np.nan
    assert_rejected(check(ctx, feed), "does not match calendar")


def test_day_outside_calendar(ctx):
    d = len(ctx["calendar"]) + 1
    assert_rejected(check(ctx, ctx["feed"].assign(d=d), expected=d), "outside calendar")


def test_empty_file(ctx):
    assert_rejected(check(ctx, ctx["feed"].iloc[:0]), "no rows")


def test_duplicate_series(ctx):
    feed = pd.concat([ctx["feed"], ctx["feed"].iloc[[0]]], ignore_index=True)
    assert_rejected(check(ctx, feed), "1 duplicate series")


def test_missing_series(ctx):
    assert_rejected(check(ctx, ctx["feed"].iloc[1:]), "1 series missing", ctx["feed"]["id"][0])


def test_unknown_series(ctx):
    extra = ctx["feed"].iloc[[0]].assign(id="NEW_ITEM_999_CA_1_evaluation")
    feed = pd.concat([ctx["feed"], extra], ignore_index=True)
    assert_rejected(check(ctx, feed), "1 unknown series", "NEW_ITEM_999")


def test_missing_series_id(ctx):
    feed = ctx["feed"].copy()
    feed.loc[0, "id"] = np.nan
    assert_rejected(check(ctx, feed), "without a series id", "1 series missing")


def test_negative_sales(ctx):
    feed = ctx["feed"].copy()
    feed.loc[[1, 2], "sales"] = -3
    assert_rejected(check(ctx, feed), "2 negative sales")


def test_nan_sales(ctx):
    feed = ctx["feed"].astype({"sales": float})
    feed.loc[4, "sales"] = np.nan
    assert_rejected(check(ctx, feed), "1 missing sales")


def test_sales_with_no_price(ctx):
    feed = ctx["feed"].copy()
    row = int(ctx["meta"].index[ctx["meta"]["id"] == feed.loc[0, "id"]][0])
    pm = ctx["price_matrix"].copy()
    pm[row, ctx["d"] - 1] = np.nan
    feed.loc[0, "sales"] = 2
    assert_rejected(check(ctx, feed, price_matrix=pm), "1 products sold units with no price")
    # zero sales without a price is fine (product not on sale), only a warning
    feed.loc[0, "sales"] = 0
    res = check(ctx, feed, price_matrix=pm)
    assert res.ok and any("no price" in w for w in res.warnings)


def test_fractional_sales_warn(ctx):
    feed = ctx["feed"].astype({"sales": float})
    feed.loc[0, "sales"] = 1.5
    res = check(ctx, feed)
    assert res.ok and any("non-integer" in w for w in res.warnings)
