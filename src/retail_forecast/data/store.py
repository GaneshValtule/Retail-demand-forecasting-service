"""Prepare M5 files into working storage and load them back as a :class:`Dataset`.

Layout under ``RF_DATA_DIR``::

    processed/meta.parquet          one row per series (sorted by id)
    processed/calendar.parquet      one row per calendar day (incl. 28 future days)
    processed/prices.parquet        weekly prices for the selected stores
    processed/sales/base.parquet    long (id, d, sales) history up to the hold-out start
    processed/sales/d_XXXX.parquet  one file per day ingested by the daily pipeline
    processed/holdout_truth.parquet held-back days (offline simulation only)
    feed/holdout/d_XXXX.csv         held-back days waiting to be released
    state.json                      feed / retraining state

Long sales frames store ``id`` as a categorical (parquet dictionary) column:
at 30k series x 1.9k days a plain string column would cost gigabytes.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.csv as pacsv

from ..config import Config
from .dataset import ID_COLS, Dataset, daily_price_matrix, fill_sales

log = logging.getLogger(__name__)

SALES_FILE = "sales_train_evaluation.csv"
PRICES_FILE = "sell_prices.csv"
CALENDAR_FILE = "calendar.csv"
FEED_COLS = ID_COLS + ["d", "date", "sales"]
CALENDAR_COLS = ["d", "date", "wm_yr_wk", "wday", "month", "year", "event_name_1", "event_type_1",
                 "event_name_2", "event_type_2", "snap_CA", "snap_TX", "snap_WI"]


def _day_num(col: str) -> int:
    return int(col.split("_")[1])


def read_calendar(path: Path) -> pd.DataFrame:
    cal = pd.read_csv(path, usecols=CALENDAR_COLS)
    cal["d"] = cal["d"].map(_day_num).astype(np.int32)
    cal["date"] = pd.to_datetime(cal["date"])
    cal = cal[CALENDAR_COLS].sort_values("d").reset_index(drop=True)
    if not np.array_equal(cal["d"].to_numpy(), np.arange(1, len(cal) + 1)):
        raise ValueError(f"{path}: calendar days are not contiguous from d_1")
    return cal


def _read_sales_wide(path: Path, stores: list[str] | None) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read the wide sales csv -> (meta sorted by id, float32 values [N, T], day numbers [T])."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in ID_COLS if c not in header]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    day_cols = [c for c in header if re.fullmatch(r"d_\d+", c)]
    if not day_cols:
        raise ValueError(f"{path}: no d_N day columns")
    days = np.array([_day_num(c) for c in day_cols])
    if not np.array_equal(days, np.arange(1, len(days) + 1)):
        raise ValueError(f"{path}: day columns are not contiguous d_1..d_{len(days)}")
    # pyarrow: multi-threaded, parses straight into float32 columns; filter before
    # converting so only the selected stores ever become a numpy matrix.
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        include_columns=ID_COLS + day_cols,
        column_types={**{c: pa.string() for c in ID_COLS}, **{c: pa.float32() for c in day_cols}}))
    null_ids = [c for c in ID_COLS if table[c].null_count]
    if null_ids:
        raise ValueError(f"{path}: empty values in id columns {null_ids}")
    if stores:
        table = table.filter(pc.is_in(table["store_id"], value_set=pa.array(stores, pa.string())))
        if table.num_rows == 0:
            raise ValueError(f"no series for stores {stores}")
    table = table.take(pc.sort_indices(table, sort_keys=[("id", "ascending")]))
    meta = pd.DataFrame({c: table[c].to_numpy(zero_copy_only=False).astype(str) for c in ID_COLS})
    dup = meta["id"].duplicated()
    if dup.any():
        raise ValueError(f"{path}: duplicate series ids, e.g. {meta['id'][dup].head(3).tolist()}")
    values = np.empty((table.num_rows, len(day_cols)), dtype=np.float32)
    for j, c in enumerate(day_cols):
        values[:, j] = table[c].to_numpy(zero_copy_only=False)  # nulls -> NaN
    del table
    bad = np.isnan(values) | (values < 0)
    if bad.any():
        raise ValueError(f"{path}: {int(bad.sum())} missing or negative sales values")
    return meta, values, days


def _read_prices(path: Path, stores: list[str]) -> pd.DataFrame:
    """Weekly prices of ``stores``; store_id/item_id as categoricals (6.8M rows for all of M5)."""
    cols = {"store_id": pa.string(), "item_id": pa.string(), "wm_yr_wk": pa.int32(),
            "sell_price": pa.float32()}
    table = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
        include_columns=list(cols), column_types=cols))
    table = table.filter(pc.is_in(table["store_id"], value_set=pa.array(stores, pa.string())))
    table = table.filter(pc.is_valid(table["sell_price"]))
    for name in ("store_id", "item_id"):
        table = table.set_column(table.schema.get_field_index(name), name,
                                 pc.dictionary_encode(table[name]))
    return table.to_pandas()


def _csv_field(value: str) -> str:
    if any(ch in value for ch in (",", '"', "\r", "\n")):
        return '"' + value.replace('"', '""') + '"'
    return value


def _write_feed_csv(path: Path, prefix: list[str], d: int, date: str, sales: np.ndarray) -> None:
    """Write one feed day (FEED_COLS) quickly; ``prefix`` holds the joined id columns per row."""
    values = sales.astype(np.int64).astype(str) if np.all(sales == np.round(sales)) else sales.astype(str)
    tail = f",{d},{date},"
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(",".join(FEED_COLS) + "\n")
        fh.write("".join(f"{p}{tail}{v}\n" for p, v in zip(prefix, values)))


def _long_frame(ids: pd.Categorical, values: np.ndarray, days: np.ndarray) -> pd.DataFrame:
    """[N, T] matrix -> long (id, d, sales) frame, series-major, id categorical."""
    n, t = values.shape
    return pd.DataFrame({
        "id": pd.Categorical.from_codes(np.repeat(np.arange(n, dtype=np.int32), t), dtype=ids.dtype),
        "d": np.tile(days.astype(np.int32), n),
        "sales": values.reshape(-1),
    })


def prepare(cfg: Config) -> dict:
    """Read the raw M5 csvs, keep the configured stores, split off the hold-out."""
    src = cfg.paths.m5_dir
    for f in (SALES_FILE, PRICES_FILE, CALENDAR_FILE):
        if not (src / f).exists():
            raise FileNotFoundError(f"{src / f} missing - run `download` or `synth` first")

    log.info("reading %s", src / SALES_FILE)
    meta, values, days = _read_sales_wide(src / SALES_FILE, cfg.stores)
    last_day = int(days[-1])
    holdout = int(cfg["data"]["holdout_days"])
    if not 0 <= holdout < last_day:
        raise ValueError(f"holdout_days={holdout} must be in [0, {last_day})")
    history_end = last_day - holdout

    cal = read_calendar(src / CALENDAR_FILE)
    if len(cal) < last_day:
        raise ValueError(f"calendar has {len(cal)} days but sales run to d_{last_day}")
    prices = _read_prices(src / PRICES_FILE, meta["store_id"].unique().tolist())

    # Inputs are validated; only now wipe and rebuild the working directories.
    p = cfg.paths
    for d in (p.processed, p.holdout.parent, p.raw):
        if d.exists():
            shutil.rmtree(d)
    p.ensure()

    meta.to_parquet(p.processed / "meta.parquet", index=False)
    cal.to_parquet(p.processed / "calendar.parquet", index=False)
    prices.to_parquet(p.processed / "prices.parquet", index=False)

    ids = pd.Categorical(meta["id"].to_numpy(), categories=meta["id"].to_numpy())
    # days are contiguous from 1, so column j holds day j + 1
    _long_frame(ids, values[:, :history_end], days[:history_end]).to_parquet(
        p.sales_dir / "base.parquet", index=False)
    truth = values[:, history_end:]
    _long_frame(ids, truth, days[history_end:]).to_parquet(
        p.processed / "holdout_truth.parquet", index=False)

    # One csv per held-back day, as the upstream system would drop it.
    prefix = [",".join(map(_csv_field, row)) for row in meta[ID_COLS].itertuples(index=False)]
    for j, d in enumerate(days[history_end:].tolist()):
        date = cal["date"].iloc[d - 1].strftime("%Y-%m-%d")
        _write_feed_csv(p.holdout / f"d_{d:04d}.csv", prefix, d, date, truth[:, j])

    state = {"history_end": history_end, "last_day": last_day,
             "last_released": history_end, "last_ingested": history_end,
             "last_retrain_day": None, "inventory_start_day": None}
    save_state(cfg, state)
    log.info("prepared %d series, history to d_%d, %d hold-out days", len(meta), history_end, holdout)
    return state


def load_state(cfg: Config) -> dict:
    with open(cfg.paths.state_file, encoding="utf-8") as fh:
        return json.load(fh)


def save_state(cfg: Config, state: dict) -> None:
    """Write the state file atomically (temp file + rename)."""
    cfg.paths.state_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = cfg.paths.state_file.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2)
    tmp.replace(cfg.paths.state_file)


def load_static(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(meta, calendar, weekly prices). Price ``store_id``/``item_id`` are categoricals."""
    p = cfg.paths.processed
    return (pd.read_parquet(p / "meta.parquet"), pd.read_parquet(p / "calendar.parquet"),
            pd.read_parquet(p / "prices.parquet"))


def load_dataset(cfg: Config, include_holdout: bool = False) -> Dataset:
    """Load everything ingested so far (or the full truth, for offline experiments)."""
    meta, cal, prices = load_static(cfg)
    files = sorted(cfg.paths.sales_dir.glob("*.parquet"))  # base.parquet, then d_XXXX in order
    if not files:
        raise FileNotFoundError("no processed sales - run `prepare` first")
    if include_holdout:  # later parts win where days overlap
        files.append(cfg.paths.processed / "holdout_truth.parquet")
    parts = [pd.read_parquet(f, columns=["id", "d", "sales"]) for f in files]
    last_day = max((int(part["d"].max()) for part in parts if len(part)), default=0)
    if last_day < 1:
        raise ValueError("processed sales are empty")

    sales = np.full((len(meta), last_day), np.nan, dtype=np.float32)
    index = pd.Index(meta["id"].astype(str))
    for f, part in zip(files, parts):
        try:
            fill_sales(sales, index, part)
        except ValueError as exc:
            raise ValueError(f"{f.name}: {exc}") from exc
    del parts

    gaps = np.isnan(sales)
    if gaps.any():
        missing_days = np.flatnonzero(gaps.all(axis=0)) + 1
        if len(missing_days):
            raise ValueError(f"days missing from processed sales: {missing_days[:10].tolist()}")
        log.warning("%d series-days missing from processed sales; filled with 0", int(gaps.sum()))
        sales[gaps] = 0.0
    return Dataset(meta=meta, sales=sales, prices=daily_price_matrix(meta, prices, cal), calendar=cal)


def append_day(cfg: Config, feed: pd.DataFrame) -> Path:
    """Persist one validated feed day as ``processed/sales/d_XXXX.parquet``."""
    d = int(feed["d"].iloc[0])
    out = cfg.paths.sales_dir / f"d_{d:04d}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    part = pd.DataFrame({
        "id": feed["id"].astype(str).to_numpy(),
        "d": np.full(len(feed), d, dtype=np.int32),
        "sales": pd.to_numeric(feed["sales"]).to_numpy(dtype=np.float32),
    })
    tmp = out.with_name(out.name + ".tmp")
    part.to_parquet(tmp, index=False)
    tmp.replace(out)  # never leave a half-written part for load_dataset to pick up
    return out
