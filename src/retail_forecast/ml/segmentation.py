"""K-means demand segments and the per-segment vs global model experiment.

Each series is described by three statistics of its daily sales over a
trailing window (``ml.segmentation.window_days``, default 364):

* ``mean``        average daily units (clustered as ``log1p(mean)``),
* ``zero_share``  share of zero-sale days (intermittency),
* ``cv``          coefficient of variation std / mean (0 for an all-zero window;
                  capped at :data:`CV_CAP` before clustering so a handful of
                  one-sale-a-year products do not dominate the scaler).

A :class:`Segmenter` standardises these and runs ``KMeans(random_state=seed)``.
Clusters are re-ordered by centroid mean demand (code 0 = slowest) and given
readable names such as ``slow_intermittent`` or ``fast_steady``, so codes are
stable across refits on similar data.

Leakage: :meth:`Segmenter.assign` only maps statistics to codes; the caller
decides the window. As a forecasting feature for target day ``d`` the window
must end at ``d - min_lag`` (see the features hook), as a classifier feature at
the end of day ``t`` it may end at ``t``.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from ..data.dataset import Dataset
from ..models.baselines import seasonal_naive
from ..evaluation.metrics import WRMSSE, wape
from ..models.tracking import git_commit, start_run
from ._common import (fold_origins, lgb_dataset, ml_cfg, model_settings, predict_point,
                      prepare_fold, train_point, write_json)

log = logging.getLogger(__name__)

CV_CAP = 5.0
UNKNOWN = "unknown"


def window_stats(sales: np.ndarray, end_day: int | np.ndarray, window: int) -> dict[str, np.ndarray]:
    """Per-series ``mean``, ``zero_share`` and ``cv`` over days ``end_day-window+1 .. end_day``.

    Days are 1-based and inclusive (column ``d-1`` holds day ``d``). ``end_day``
    is an int (result shape ``[N]``) or a 1-D array of days (result ``[N, len]``).
    NaN where the window is incomplete (starts before day 1 or ends after the
    data). NaN sales count as zero sales.
    """
    S = np.nan_to_num(np.asarray(sales, dtype=np.float64), nan=0.0)
    if S.ndim != 2:
        raise ValueError("sales must be [n_series, n_days]")
    window = int(window)
    if window < 1:
        raise ValueError("window must be >= 1")
    n, T = S.shape
    scalar = np.ndim(end_day) == 0
    e = np.atleast_1d(np.asarray(end_day, dtype=np.int64))
    s = e - window                                    # exclusive start in cumsum coordinates
    valid = (s >= 0) & (e <= T)
    e_ = np.clip(e, 0, T)
    s_ = np.clip(s, 0, T)

    def csum(x: np.ndarray) -> np.ndarray:
        c = np.zeros((n, T + 1), dtype=np.float64)
        np.cumsum(x, axis=1, out=c[:, 1:])
        return c

    C, C2, Z = csum(S), csum(S * S), csum((S == 0).astype(np.float64))
    tot = C[:, e_] - C[:, s_]
    tot2 = C2[:, e_] - C2[:, s_]
    zeros = Z[:, e_] - Z[:, s_]
    mean = tot / window
    var = np.maximum(tot2 / window - mean ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        cv = np.where(mean > 0, np.sqrt(var) / np.where(mean > 0, mean, 1.0), 0.0)
    zero_share = zeros / window
    out = {"mean": mean, "zero_share": zero_share, "cv": cv}
    for k in out:
        out[k][:, ~valid] = np.nan
        if scalar:
            out[k] = out[k][:, 0]
    return out


def _names(centers_raw: np.ndarray) -> list[str]:
    """Readable names for centroids sorted by mean demand (ascending)."""
    k = len(centers_raw)
    levels = ["slow", "medium", "fast"] if k >= 3 else (["slow", "fast"] if k == 2 else ["all"])
    names = []
    for rank, (mean, zero_share, cv) in enumerate(centers_raw):
        lvl = levels[int(round(rank * (len(levels) - 1) / max(k - 1, 1)))]
        pattern = "intermittent" if zero_share >= 0.5 else ("erratic" if cv >= 1.0 else "steady")
        names.append(f"{lvl}_{pattern}")
    seen: dict[str, int] = {}
    for n in names:
        seen[n] = seen.get(n, 0) + 1
    if len(seen) < k:  # disambiguate duplicates in demand order: name_1, name_2, ...
        idx: dict[str, int] = {}
        for i, n in enumerate(names):
            if seen[n] > 1:
                idx[n] = idx.get(n, 0) + 1
                names[i] = f"{n}_{idx[n]}"
    return names


@dataclass
class Segmenter:
    n_clusters: int = 4
    window: int = 364
    seed: int = 42
    labels: list[str] = field(default_factory=list)
    scaler_mean: np.ndarray | None = None      # [3]
    scaler_scale: np.ndarray | None = None     # [3]
    centers: np.ndarray | None = None          # [k, 3] scaled space, ordered by mean demand
    centers_raw: np.ndarray | None = None      # [k, 3] mean, zero_share, cv
    fit_window: int | None = None              # window actually used by fit (<= window)
    counts: list[int] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg) -> "Segmenter":
        s = ml_cfg(cfg, "segmentation")
        return cls(n_clusters=int(s.get("n_clusters", 4)), window=int(s.get("window_days", 364)),
                   seed=int(cfg["model"]["seed"]))

    @property
    def fitted(self) -> bool:
        return self.centers is not None

    @staticmethod
    def _matrix(mean, zero_share, cv) -> np.ndarray:
        mean, zero_share, cv = (np.asarray(a, dtype=np.float64) for a in (mean, zero_share, cv))
        return np.stack([np.log1p(np.clip(mean, 0, None)), zero_share,
                         np.minimum(cv, CV_CAP)], axis=-1)

    def _stats_at_end(self, sales: np.ndarray) -> dict[str, np.ndarray]:
        T = np.asarray(sales).shape[1]
        w = min(self.window, T)
        return window_stats(sales, T, w)

    def fit(self, sales: np.ndarray) -> "Segmenter":
        """Fit on the stats of the last ``window`` columns (fewer if the data is shorter)."""
        sales = np.asarray(sales)
        st = self._stats_at_end(sales)
        self.fit_window = min(self.window, sales.shape[1])
        X = self._matrix(st["mean"], st["zero_share"], st["cv"])
        X = X[np.isfinite(X).all(axis=1)]
        if len(X) == 0:
            raise ValueError("no series with complete stats to segment")
        k = max(1, min(self.n_clusters, len(np.unique(X, axis=0))))
        scaler = StandardScaler().fit(X)
        Z = scaler.transform(X)
        km = KMeans(n_clusters=k, random_state=self.seed, n_init=10).fit(Z)
        raw = scaler.inverse_transform(km.cluster_centers_)
        order = np.argsort(raw[:, 0], kind="stable")            # by log1p(mean) ascending
        self.scaler_mean = scaler.mean_.astype(np.float64)
        self.scaler_scale = scaler.scale_.astype(np.float64)
        self.centers = km.cluster_centers_[order].astype(np.float64)
        raw = raw[order]
        self.centers_raw = np.column_stack([np.expm1(raw[:, 0]), raw[:, 1], raw[:, 2]])
        self.labels = _names(self.centers_raw)
        remap = np.empty(k, dtype=np.int64)
        remap[order] = np.arange(k)
        self.counts = np.bincount(remap[km.labels_], minlength=k).astype(int).tolist()
        return self

    def assign(self, mean, zero_share, cv) -> np.ndarray:
        """Segment codes (float, 0 = slowest) for stats of any shape; NaN where any input is NaN."""
        if not self.fitted:
            raise RuntimeError("Segmenter is not fitted")
        X = self._matrix(mean, zero_share, cv)
        shape = X.shape[:-1]
        flat = X.reshape(-1, 3)
        ok = np.isfinite(flat).all(axis=1)
        out = np.full(flat.shape[0], np.nan, dtype=np.float64)
        if ok.any():
            Z = (flat[ok] - self.scaler_mean) / self.scaler_scale
            # nearest centroid, chunked to bound memory for millions of rows
            codes = np.empty(len(Z), dtype=np.float64)
            step = 1_000_000
            for i in range(0, len(Z), step):
                z = Z[i:i + step]
                d2 = ((z[:, None, :] - self.centers[None, :, :]) ** 2).sum(axis=2)
                codes[i:i + step] = d2.argmin(axis=1)
            out[ok] = codes
        return out.reshape(shape)

    def codes_at(self, sales: np.ndarray, end_day: int | np.ndarray | None = None) -> np.ndarray:
        """Codes from the window ending at ``end_day`` (default: last column); a window longer
        than the data falls back to the fitted (shorter) window."""
        sales = np.asarray(sales)
        end = sales.shape[1] if end_day is None else end_day
        w = self.window if self.fit_window is None else self.fit_window
        st = window_stats(sales, end, w)
        return self.assign(st["mean"], st["zero_share"], st["cv"])

    def name_of(self, codes: np.ndarray) -> np.ndarray:
        codes = np.asarray(codes, dtype=np.float64)
        names = np.array(self.labels + [UNKNOWN], dtype=object)
        idx = np.where(np.isfinite(codes), np.nan_to_num(codes, nan=0), len(self.labels)).astype(int)
        return names[idx]

    def label_series(self, sales: np.ndarray) -> np.ndarray:
        """Segment name per series from the window ending at the last column."""
        return self.name_of(self.codes_at(sales))

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        def arr(a):
            return None if a is None else np.asarray(a).tolist()
        return {"n_clusters": self.n_clusters, "window": self.window, "seed": self.seed,
                "labels": list(self.labels), "scaler_mean": arr(self.scaler_mean),
                "scaler_scale": arr(self.scaler_scale), "centers": arr(self.centers),
                "centers_raw": arr(self.centers_raw), "fit_window": self.fit_window,
                "counts": list(self.counts)}

    @classmethod
    def from_dict(cls, d: dict) -> "Segmenter":
        def arr(a):
            return None if a is None else np.asarray(a, dtype=np.float64)
        return cls(n_clusters=int(d["n_clusters"]), window=int(d["window"]), seed=int(d["seed"]),
                   labels=list(d.get("labels") or []), scaler_mean=arr(d.get("scaler_mean")),
                   scaler_scale=arr(d.get("scaler_scale")), centers=arr(d.get("centers")),
                   centers_raw=arr(d.get("centers_raw")), fit_window=d.get("fit_window"),
                   counts=list(d.get("counts") or []))

    def profile(self) -> list[dict]:
        """Centroids in original units, for reports."""
        if not self.fitted:
            return []
        return [{"code": i, "segment": name, "mean": float(m), "zero_share": float(z), "cv": float(c),
                 "n_series": int(self.counts[i]) if i < len(self.counts) else None}
                for i, (name, (m, z, c)) in enumerate(zip(self.labels, self.centers_raw))]


# -- experiment: one global model vs one model per segment --------------------------------

def _subset_scorer(hist: Dataset, rows: np.ndarray) -> WRMSSE:
    return WRMSSE(hist.meta.iloc[rows].reset_index(drop=True), hist.sales[rows], hist.prices[rows])


def per_segment_experiment(cfg, ds: Dataset, end_day: int | None = None,
                           folds: int | None = None, num_boost_round: int | None = None,
                           min_train_rows: int | None = None) -> dict:
    """Rolling-origin backtest of the Tweedie point model: one global model vs one model per
    segment (segments fitted at each fold's origin on data up to the origin).

    Both variants use identical feature rows; the per-segment variant only restricts the
    training rows to the segment. A segment with fewer than ``min_train_rows`` training rows
    (default ``4 * min_data_in_leaf``) falls back to the global model (recorded in the report).
    Writes ``reports/segmentation.json`` and ``reports/segmentation.md``.
    """
    t_start = time.time()
    end_day = int(end_day or ds.last_day)
    folds = int(folds or cfg["backtest"].get("folds", 3))
    H = int(cfg["backtest"].get("horizon", 28))
    ds = ds.truncate(end_day)
    ms = model_settings(cfg)
    if num_boost_round:
        ms["num_boost_round"] = int(num_boost_round)
    min_rows = int(min_train_rows or 4 * int(ms["params"].get("min_data_in_leaf", 20)))
    threads = int(ms["params"].get("num_threads", 0) or 0)
    origins = fold_origins(end_day, folds, H)

    fold_out = []
    seg_acc: dict[str, dict[str, list]] = {}
    for i, origin in enumerate(origins, start=1):
        t0 = time.time()
        fold = prepare_fold(cfg, ds, origin, H)
        hist = ds.truncate(origin)
        seg = Segmenter.from_config(cfg).fit(hist.sales)
        codes = seg.codes_at(hist.sales).astype(int)          # complete at the origin (fit window)
        X_test = fold.test[fold.feats]
        g_booster = train_point(lgb_dataset(fold.train, fold.feats,
                                            ms["params"].get("max_bin", 255)),
                                ms["params"], ms["num_boost_round"],
                                ms["tweedie_variance_power"], ms["seed"])
        g_pred = fold.to_matrix(predict_point(g_booster, X_test, fold.on_sale, threads))
        s_pred = g_pred.copy()
        train_seg = codes[fold.train["row"].to_numpy()]
        test_seg = codes[fold.test["row"].to_numpy()]
        seg_info = []
        for c, name in enumerate(seg.labels):
            rows = np.flatnonzero(codes == c)
            tr = fold.train[train_seg == c]
            fallback = len(rows) == 0 or len(tr) < min_rows
            if not fallback:
                b = train_point(lgb_dataset(tr, fold.feats, ms["params"].get("max_bin", 255)),
                                ms["params"], ms["num_boost_round"],
                                ms["tweedie_variance_power"], ms["seed"])
                te = test_seg == c
                p = predict_point(b, X_test[te], fold.on_sale[te], threads)
                s_pred[rows] = p.reshape(len(rows), H)    # test rows are series-major
            info = {"segment": name, "code": c, "n_series": int(len(rows)),
                    "n_train_rows": int(len(tr)), "fallback_to_global": bool(fallback)}
            if len(rows):
                sn = seasonal_naive(hist.sales[rows], H)
                y = fold.y[rows]
                sc = _subset_scorer(hist, rows)
                for key, pred in (("global", g_pred[rows]), ("per_segment", s_pred[rows]),
                                  ("snaive", sn)):
                    info[f"{key}_wrmsse"] = sc.score(y, pred)[0]
                    info[f"{key}_wape"] = wape(y, pred)
                acc = seg_acc.setdefault(name, {})
                for k, v in info.items():
                    if k.endswith(("_wrmsse", "_wape")) or k in ("n_series", "fallback_to_global"):
                        acc.setdefault(k, []).append(v)
            seg_info.append(info)
        g_total = fold.scorer.score(fold.y, g_pred)[0]
        s_total = fold.scorer.score(fold.y, s_pred)[0]
        fold_out.append({
            "fold": i, "origin": origin, "seconds": time.time() - t0,
            "global": {"wrmsse": g_total, "wape": wape(fold.y, g_pred)},
            "per_segment": {"wrmsse": s_total, "wape": wape(fold.y, s_pred)},
            "segments": seg_info, "segment_profile": seg.profile(),
        })
        log.info("segmentation fold %d d_%d: global %.4f per-segment %.4f (%.0fs)", i, origin,
                 g_total, s_total, time.time() - t0)

    def mean(xs):
        xs = [x for x in xs if x is not None and np.isfinite(x)]
        return float(np.mean(xs)) if xs else None

    summary = {
        "global_wrmsse": mean(f["global"]["wrmsse"] for f in fold_out),
        "per_segment_wrmsse": mean(f["per_segment"]["wrmsse"] for f in fold_out),
        "global_wape": mean(f["global"]["wape"] for f in fold_out),
        "per_segment_wape": mean(f["per_segment"]["wape"] for f in fold_out),
    }
    summary["improvement_pct"] = (100.0 * (1 - summary["per_segment_wrmsse"] / summary["global_wrmsse"])
                                  if summary["global_wrmsse"] else None)
    per_fold_wins = sum(f["per_segment"]["wrmsse"] < f["global"]["wrmsse"] for f in fold_out)
    segments = {name: {k: (mean(v) if k != "fallback_to_global" else int(sum(v)))
                       for k, v in acc.items()} for name, acc in seg_acc.items()}
    result = {
        "folds": fold_out, "mean": summary, "segments": segments,
        "per_segment_wins_folds": int(per_fold_wins),
        "winner": "per_segment" if (summary["per_segment_wrmsse"] or np.inf)
                  < (summary["global_wrmsse"] or np.inf) else "global",
        "settings": {"n_clusters": Segmenter.from_config(cfg).n_clusters,
                     "window_days": Segmenter.from_config(cfg).window, "folds": folds,
                     "horizon": H, "end_day": end_day, "num_boost_round": ms["num_boost_round"],
                     "min_train_rows": min_rows, "model": "point (Tweedie) only"},
        "n_series": int(ds.n_series), "seconds": time.time() - t_start, "git_commit": git_commit(),
    }
    reports = cfg.paths.reports
    write_json(reports / "segmentation.json", result)
    (reports / "segmentation.md").write_text(_markdown(result), encoding="utf-8")
    with start_run(cfg, "segmentation") as run:
        run.log_params({**result["settings"], "n_series": ds.n_series})
        run.log_metrics({**{k: v for k, v in summary.items()}, "seconds": result["seconds"]})
        run.set_tags({"stage": "segmentation", "data_cutoff_day": str(end_day)})
    return result


def _fmt(x, nd=4):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def _markdown(r: dict) -> str:
    m, s = r["mean"], r["settings"]
    lines = [
        "# Segmentation: per-segment models vs one global model", "",
        f"K-means ({s['n_clusters']} clusters) on log1p(mean), zero share and CV of daily sales over "
        f"the last {s['window_days']} days, refitted at each fold origin on data up to the origin. "
        f"Point (Tweedie) LightGBM, {s['num_boost_round']} rounds, {s['folds']} rolling folds of "
        f"{s['horizon']} days ending d_{s['end_day']}; {r['n_series']} series.", "",
        "| | WRMSSE | WAPE |", "|---|---|---|",
        f"| Global model | {_fmt(m['global_wrmsse'])} | {_fmt(m['global_wape'])} |",
        f"| One model per segment | {_fmt(m['per_segment_wrmsse'])} | {_fmt(m['per_segment_wape'])} |",
        "",
        f"Per-segment vs global: {_fmt(m['improvement_pct'], 2)}% WRMSSE improvement "
        f"(positive = per-segment better); per-segment wins {r['per_segment_wins_folds']} of "
        f"{len(r['folds'])} folds. **Winner: {r['winner'].replace('_', '-')}.**", "",
        "## Error per segment (mean over folds)", "",
        "WRMSSE here is computed on each segment's own hierarchy (scales and weights of that "
        "segment only), so values are comparable across models but not across segments.", "",
        "| Segment | Series | Global WRMSSE | Per-seg WRMSSE | Snaive WRMSSE | Global WAPE | "
        "Per-seg WAPE | Snaive WAPE | Fallback folds |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, v in r["segments"].items():
        lines.append(
            f"| {name} | {_fmt(v.get('n_series'), 0)} | {_fmt(v.get('global_wrmsse'))} | "
            f"{_fmt(v.get('per_segment_wrmsse'))} | {_fmt(v.get('snaive_wrmsse'))} | "
            f"{_fmt(v.get('global_wape'))} | {_fmt(v.get('per_segment_wape'))} | "
            f"{_fmt(v.get('snaive_wape'))} | {v.get('fallback_to_global', 0)} |")
    lines += ["", "## Segment profiles (last fold)", "",
              "| Code | Segment | Mean units/day | Zero share | CV | Series |", "|---|---|---|---|---|---|"]
    for p in r["folds"][-1]["segment_profile"]:
        lines.append(f"| {p['code']} | {p['segment']} | {_fmt(p['mean'], 2)} | "
                     f"{_fmt(p['zero_share'], 2)} | {_fmt(p['cv'], 2)} | {p['n_series']} |")
    lines += ["", f"Run time {r['seconds']:.0f} s.", ""]
    return "\n".join(lines)


def segment_frame(ds: Dataset, segmenter: Segmenter) -> pd.DataFrame:
    """``id, store_id, item_id, segment`` at the last day of ``ds`` (for ``items.segment``)."""
    names = segmenter.label_series(ds.sales)
    return pd.DataFrame({"id": ds.meta["id"].astype(str).to_numpy(),
                         "store_id": ds.meta["store_id"].astype(str).to_numpy(),
                         "item_id": ds.meta["item_id"].astype(str).to_numpy(),
                         "segment": names})
