"""Where does the model fail? Segment the backtest errors.

Segments (all defined with data known at each fold's origin, except the
event flag, which comes from the published calendar):

* category          ``cat_id``
* sales velocity    fast vs slow: mean daily sales over the 91 days before the
                    origin, split at the median across series
* day type          event day (``event_name_1`` set) vs normal day
* history           short (< 365 days since first sale at the origin, incl.
                    never sold) vs established

Per segment: WAPE of LightGBM (point) and seasonal naive, bias, and q10-q90
coverage of both. Writes ``reports/error_analysis.md`` and ``.csv``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.dataset import Dataset
from ..features.build import first_sale_day
from .metrics import coverage, wape

log = logging.getLogger(__name__)

VELOCITY_DAYS = 91
SHORT_HISTORY_DAYS = 365
COV_LOW, COV_HIGH = 0.75, 0.85


def _segment_columns(ds: Dataset, pred: pd.DataFrame) -> pd.DataFrame:
    pred = pred.copy()
    if "origin" not in pred:
        pred["origin"] = pred.groupby("fold")["d"].transform("min") - 1
    rows = pred["row"].to_numpy()
    pred["category"] = ds.meta["cat_id"].to_numpy()[rows]
    vel = np.empty(len(pred), dtype=object)
    hist = np.empty(len(pred), dtype=object)
    for origin, idx in pred.groupby("origin").indices.items():
        origin = int(origin)
        known = ds.sales[:, :origin]
        mean = known[:, max(0, origin - VELOCITY_DAYS):].mean(axis=1)
        fast = mean > np.median(mean)
        vel[idx] = np.where(fast[rows[idx]], "fast", "slow")
        since = origin + 1 - first_sale_day(known)          # days since first sale (<=0: never)
        short = (since < SHORT_HISTORY_DAYS) | (since <= 0)
        hist[idx] = np.where(short[rows[idx]], "short (<365d)", "established")
    pred["velocity"] = vel
    pred["history"] = hist
    has_event = ds.calendar["event_name_1"].notna().to_numpy()
    pred["day_type"] = np.where(has_event[pred["d"].to_numpy() - 1], "event day", "normal day")
    return pred


def _stats(g: pd.DataFrame) -> dict:
    y = g["y"].to_numpy(dtype=np.float64)
    units = y.sum()
    has_lgbm = g["point"].notna().all()
    out = {"rows": len(g), "series": g["row"].nunique(), "units": float(units),
           "mean_daily_sales": float(y.mean()) if len(y) else float("nan"),
           "zero_share": float((y == 0).mean()) if len(y) else float("nan"),
           "lgbm_wape": wape(y, g["point"]) if has_lgbm else np.nan,
           "snaive_wape": wape(y, g["snaive"]),
           "ma28_wape": wape(y, g["ma28"]),
           "lgbm_bias": float((g["point"].sum() - units) / units) if has_lgbm and units else np.nan,
           "lgbm_coverage": coverage(y, g["q10"], g["q90"]) if has_lgbm else np.nan,
           "snaive_coverage": coverage(y, g["snaive_lo"], g["snaive_hi"])}
    out["wape_gain_pct"] = (100 * (1 - out["lgbm_wape"] / out["snaive_wape"])
                            if out["snaive_wape"] and out["snaive_wape"] == out["snaive_wape"]
                            else np.nan)
    return out


def segment_table(ds: Dataset, pred: pd.DataFrame) -> pd.DataFrame:
    pred = _segment_columns(ds, pred)
    rows = [{"segment_type": "all", "segment": "all", **_stats(pred)}]
    for col in ["category", "velocity", "day_type", "history"]:
        for seg, g in pred.groupby(col, sort=True):
            rows.append({"segment_type": col, "segment": str(seg), **_stats(g)})
    return pd.DataFrame(rows)


def _fmt(v, pct=False, digits=3) -> str:
    if v is None or (isinstance(v, float) and v != v):
        return "-"
    if pct:
        return f"{v:+.1f}%"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:.{digits}f}"


def _findings(tab: pd.DataFrame) -> list[str]:
    """Plain-language findings generated from the segment numbers."""
    allrow = tab.iloc[0]
    segs = tab[tab["segment_type"] != "all"]
    out = []
    worst = segs.sort_values("lgbm_wape", ascending=False).iloc[0]
    out.append(f"Highest LightGBM WAPE: **{worst['segment']}** ({worst['segment_type']}) at "
               f"{worst['lgbm_wape']:.3f} vs {allrow['lgbm_wape']:.3f} overall "
               f"(zero-sale share {worst['zero_share']:.0%}, mean {worst['mean_daily_sales']:.2f} "
               "units/day).")
    losing = segs[segs["lgbm_wape"] >= segs["snaive_wape"]]
    if len(losing):
        names = ", ".join(f"{r.segment} ({r.lgbm_wape:.3f} vs {r.snaive_wape:.3f})"
                          for r in losing.itertuples())
        out.append(f"LightGBM does **not** beat seasonal naive on WAPE in: {names}.")
    else:
        small = segs.sort_values("wape_gain_pct").iloc[0]
        out.append(f"LightGBM beats seasonal naive in every segment; the smallest gain is "
                   f"**{small['segment']}** ({small['wape_gain_pct']:+.1f}% WAPE).")
    biased = segs[segs["lgbm_bias"].abs() > 0.10].sort_values("lgbm_bias", key=np.abs,
                                                              ascending=False)
    for r in biased.head(3).itertuples():
        word = "over" if r.lgbm_bias > 0 else "under"
        out.append(f"Systematic {word}-forecast on **{r.segment}**: total forecast is "
                   f"{r.lgbm_bias:+.0%} vs actual units.")
    off = segs[(segs["lgbm_coverage"] < COV_LOW) | (segs["lgbm_coverage"] > COV_HIGH)]
    for r in off.itertuples():
        word = "too narrow" if r.lgbm_coverage < COV_LOW else "too wide"
        out.append(f"q10-q90 range is {word} on **{r.segment}**: coverage {r.lgbm_coverage:.0%} "
                   f"(target 75-85%).")
    if not len(off):
        out.append("q10-q90 coverage is inside 75-85% in every segment.")
    vel = segs[segs["segment_type"] == "velocity"].set_index("segment")
    if {"fast", "slow"} <= set(vel.index):
        out.append(f"Slow sellers are harder in relative terms: WAPE {vel.loc['slow', 'lgbm_wape']:.3f} "
                   f"vs {vel.loc['fast', 'lgbm_wape']:.3f} for fast sellers; with "
                   f"{vel.loc['slow', 'zero_share']:.0%} zero-sale days the error is mostly "
                   "timing noise of single units." if vel.loc["slow", "lgbm_wape"]
                   > vel.loc["fast", "lgbm_wape"] else
                   f"Fast sellers have the higher WAPE ({vel.loc['fast', 'lgbm_wape']:.3f} vs "
                   f"{vel.loc['slow', 'lgbm_wape']:.3f}).")
    return out


def _markdown(tab: pd.DataFrame, meta: dict) -> str:
    lines = ["# Error analysis", "",
             f"Backtest predictions: {meta['folds']} fold(s), {meta['n_series']:,} series, "
             f"{meta['rows']:,} product-days (origins {meta['origins']}).", "",
             "WAPE = sum|y - ŷ| / sum y (lower is better); bias = (sum ŷ - sum y) / sum y; "
             "coverage = share of actuals inside q10-q90 (target 75-85%). Velocity split at the "
             f"median of mean daily sales over the {VELOCITY_DAYS} days before each origin; short "
             f"history = fewer than {SHORT_HISTORY_DAYS} days since first sale.", ""]
    header = ("| segment | series | units | zero share | LGBM WAPE | sNaive WAPE | gain | "
              "LGBM bias | LGBM cov | sNaive cov |")
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    titles = {"all": "Overall", "category": "By category", "velocity": "Fast vs slow sellers",
              "day_type": "Event days vs normal days", "history": "Short vs established history"}
    for st, title in titles.items():
        sub = tab[tab["segment_type"] == st]
        if not len(sub):
            continue
        lines += [f"## {title}", "", header, sep]
        for r in sub.itertuples():
            lines.append(f"| {r.segment} | {r.series:,} | {r.units:,.0f} | {r.zero_share:.0%} | "
                         f"{_fmt(r.lgbm_wape)} | {_fmt(r.snaive_wape)} | "
                         f"{_fmt(r.wape_gain_pct, pct=True)} | {_fmt(r.lgbm_bias, digits=3)} | "
                         f"{_fmt(r.lgbm_coverage)} | {_fmt(r.snaive_coverage)} |")
        lines.append("")
    lines += ["## Where it fails", ""] + [f"- {f}" for f in _findings(tab)] + [""]
    lines += ["## What was tried", ""] + [f"- {t}" for t in meta["tried"]] + [""]
    return "\n".join(lines)


def _tried(cfg) -> list[str]:
    out = ["Direct multi-horizon model: every sales feature uses data at least 28 days old, so "
           "one model covers all 28 days without recursion (no error feedback, but no use of "
           "the most recent four weeks either).",
           "Tweedie objective for the point forecast (zero-inflated counts) instead of L2.",
           "Separate quantile models for q10/q50/q90, sorted to avoid crossing."]
    bt = cfg.paths.reports / "backtest.json"
    if bt.exists():
        try:
            b = json.loads(bt.read_text(encoding="utf-8"))
            m = b["mean"]
            if m.get("lgbm_coverage_raw") is not None and m.get("lgbm_coverage") is not None:
                out.append(f"Interval calibration (per-tail scale of q10/q90 around q50, fitted on "
                           f"the 28 days before each cut-off): mean coverage "
                           f"{m['lgbm_coverage_raw']:.3f} raw -> {m['lgbm_coverage']:.3f} calibrated.")
            out.append(f"Backtest mean WRMSSE: LightGBM {m['lgbm_wrmsse']:.3f}, seasonal naive "
                       f"{m['snaive_wrmsse']:.3f}, 28-day MA {m['ma28_wrmsse']:.3f} "
                       f"({m['improvement_pct']:+.1f}% vs seasonal naive).")
        except (KeyError, TypeError, ValueError):
            log.warning("could not read %s", bt)
    return out


def run_error_analysis(cfg, ds: Dataset, predictions_path=None) -> Path:
    """Segment backtest errors; returns the path of ``reports/error_analysis.md``.

    ``ds`` must contain the series of the backtest (same row order) and the
    history before each origin. Runs the backtest first when no predictions
    file exists.
    """
    reports = cfg.paths.reports
    reports.mkdir(parents=True, exist_ok=True)
    path = Path(predictions_path) if predictions_path else reports / "backtest_predictions.parquet"
    if not path.exists():
        if predictions_path:
            raise FileNotFoundError(path)
        log.info("no backtest predictions at %s - running the backtest first", path)
        from .backtest import run_backtest
        run_backtest(cfg, ds)
    pred = pd.read_parquet(path)
    if pred["row"].max() >= ds.n_series:
        raise ValueError("predictions reference series not in the dataset")
    if "fold" not in pred:
        pred["fold"] = 1
    tab = segment_table(ds, pred)
    tab.to_csv(reports / "error_analysis.csv", index=False)
    origins = sorted(int(o) for o in (pred["origin"].unique() if "origin" in pred
                                      else pred.groupby("fold")["d"].min() - 1))
    meta = {"folds": pred["fold"].nunique(), "n_series": int(pred["row"].nunique()),
            "rows": len(pred), "origins": ", ".join(f"d_{o}" for o in origins),
            "tried": _tried(cfg)}
    out = reports / "error_analysis.md"
    out.write_text(_markdown(tab, meta), encoding="utf-8")
    log.info("error analysis written to %s", out)
    return out
