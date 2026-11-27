"""Data checks run on every daily load. A day that fails any check is rejected."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .store import FEED_COLS


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _examples(values) -> list[str]:
    return sorted(map(str, values))[:3]


def validate_day(feed: pd.DataFrame, *, expected_day: int, meta: pd.DataFrame,
                 calendar: pd.DataFrame, price_matrix: np.ndarray) -> ValidationResult:
    """Check one day of feed data.

    * schema: required columns present, ``d`` integer, sales numeric
    * dates: exactly one day, the next expected one, matching the calendar
    * coverage: every known series exactly once, no unknown series
    * values: no missing or negative sales
    * prices: no product sells units in a week where it has no price
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = [c for c in FEED_COLS if c not in feed.columns]
    if missing_cols:
        return ValidationResult(False, [f"missing columns: {missing_cols}"])
    if feed.empty:
        return ValidationResult(False, ["file holds no rows"])

    sales = feed["sales"]
    if pd.api.types.is_bool_dtype(sales):
        return ValidationResult(False, ["sales column is not numeric (bool)"])
    if not pd.api.types.is_numeric_dtype(sales):
        coerced = pd.to_numeric(sales.astype("string").str.strip(), errors="coerce")
        bad = coerced.isna() & sales.notna()
        if bad.any():
            return ValidationResult(False, [f"sales column is not numeric, e.g. "
                                            f"{_examples(sales[bad].unique())}"])
        sales = coerced
    sales = sales.to_numpy(dtype=np.float64, na_value=np.nan)

    d_col = pd.to_numeric(feed["d"], errors="coerce")
    if d_col.isna().any() or (d_col != d_col.round()).any():
        return ValidationResult(False, ["d column must hold integer day numbers"])
    days = d_col.unique()
    if len(days) != 1:
        return ValidationResult(False, [f"file holds {len(days)} days, expected 1"])
    d = int(days[0])
    if d != expected_day:
        kind = "missing date(s) before it" if d > expected_day else "already loaded"
        errors.append(f"got d_{d}, expected d_{expected_day} ({kind})")
    if d < 1 or d > len(calendar):
        errors.append(f"d_{d} outside calendar d_1..d_{len(calendar)}")
    else:
        cal_date = pd.Timestamp(calendar["date"].iloc[d - 1]).strftime("%Y-%m-%d")
        dates = feed["date"].astype("string").fillna("<missing>").unique()
        if len(dates) != 1 or dates[0] != cal_date:
            errors.append(f"date {list(dates)[:3]} does not match calendar {cal_date} for d_{d}")

    ids = feed["id"]
    if ids.isna().any():
        errors.append(f"{int(ids.isna().sum())} rows without a series id")
    ids = ids.dropna().astype(str)
    dup = ids.duplicated()
    if dup.any():
        errors.append(f"{int(dup.sum())} duplicate series rows, e.g. {_examples(ids[dup].unique())}")
    known = set(meta["id"].astype(str))
    got = set(ids)
    if got - known:
        errors.append(f"{len(got - known)} unknown series, e.g. {_examples(got - known)}")
    if known - got:
        errors.append(f"{len(known - got)} series missing, e.g. {_examples(known - got)}")

    if np.isnan(sales).any():
        errors.append(f"{int(np.isnan(sales).sum())} missing sales values")
    neg = sales < 0
    if neg.any():
        errors.append(f"{int(neg.sum())} negative sales values")

    if not errors:
        frac = sales != np.round(sales)
        if frac.any():
            warnings.append(f"{int(frac.sum())} non-integer sales values")
        if d <= price_matrix.shape[1]:
            rows = pd.Index(meta["id"].astype(str)).get_indexer(ids)
            price = price_matrix[rows, d - 1]
            no_price = np.isnan(price) & (sales > 0)
            if no_price.any():
                errors.append(f"{int(no_price.sum())} products sold units with no price, "
                              f"e.g. {ids.to_numpy()[no_price][:3].tolist()}")
            unpriced = int(np.isnan(price).sum())
            if unpriced:
                warnings.append(f"{unpriced} series have no price (not on sale)")
        else:
            warnings.append(f"no price data for d_{d}; price check skipped")

    return ValidationResult(not errors, errors, warnings)
