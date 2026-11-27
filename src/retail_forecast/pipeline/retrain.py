"""Scheduled retraining with a champion / challenger promotion rule.

At day ``T`` (last day of data released so far):

1. A candidate with the current config is trained on data to ``T - 28``.
2. Candidate and live model are both scored on ``T-27 .. T`` with
   :func:`evaluate_window` (same WRMSSE scale/weights, same actuals).
3. Promote iff ``cand_wrmsse <= live_wrmsse * (1 - min_improvement)`` and the
   candidate's q10-q90 coverage is within ``[coverage_low, coverage_high]``.
4. On promotion the candidate config is refit on all data to ``T``,
   registered and set live. Every decision goes to the ``promotions`` table.

Fairness of the comparison. The live artifact was usually fitted on data up to
its own cut-off ``c`` > ``T - 28``, i.e. it has *seen* part of the evaluation
window, which would make it nearly unbeatable. So the live side is scored with
its *backtest twin*: the model fitted with the live version's configuration at
``c - 28`` that was used to compute the version's metrics when it was
registered (saved next to it as ``backtest_model/``). Scored from origin
``T - 28``, the twin is exactly as stale (``T - c`` days) as the live model is
in production, while the candidate is as fresh as its refit-to-``T`` would be.
Both sides are therefore out-of-sample and the comparison measures what
promotion would actually change. If a version has no twin, the live artifact
itself is used when its cut-off is ``<= T - 28``, otherwise its configuration
is refit at ``c - 28``.

v2 (see ``ml_hooks``): every fit drops anomalous item-days recorded in
``processed/anomalies.parquet`` from its training targets (when
``ml.anomaly.exclude_from_training``); each retrain also refreshes the
stockout classifier from a panel chunk replayed with the candidate's backtest
twin (cut-off ``T - 28``, no extra model fit) and refits the anomaly detector
at ``T``. The risk metrics go to the new version on promotion, otherwise they
update the live version's ``model_versions.risk_*``.
"""
from __future__ import annotations

import logging
import math
import tempfile
import time
from pathlib import Path

from ..config import Config
from ..data.dataset import Dataset
from . import common, ml_hooks

log = logging.getLogger(__name__)

BACKTEST_DIR = "backtest_model"


# -- promotion rule -------------------------------------------------------------
def _finite(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def promotion_decision(candidate_wrmsse, live_wrmsse, candidate_coverage, *,
                       min_improvement: float = 0.01, coverage_low: float = 0.75,
                       coverage_high: float = 0.85) -> tuple[bool, str]:
    """Return ``(promote, reason)``. ``live_wrmsse=None`` means there is no live model."""
    cov_txt = (f"candidate coverage {candidate_coverage:.3f}" if _finite(candidate_coverage)
               else "candidate coverage n/a")
    band = f"[{coverage_low:.2f}, {coverage_high:.2f}]"
    if not _finite(candidate_wrmsse):
        return False, f"not promoted: candidate WRMSSE is not finite ({candidate_wrmsse}); {cov_txt}"
    cov_ok = _finite(candidate_coverage) and coverage_low <= candidate_coverage <= coverage_high
    if not _finite(live_wrmsse):
        return True, (f"promoted: no live model to compare against; candidate WRMSSE "
                      f"{candidate_wrmsse:.4f}, {cov_txt}")
    threshold = live_wrmsse * (1 - min_improvement)
    gain = (1 - candidate_wrmsse / live_wrmsse) if live_wrmsse > 0 else 0.0
    acc_ok = candidate_wrmsse <= threshold
    head = (f"candidate WRMSSE {candidate_wrmsse:.4f} vs live {live_wrmsse:.4f} "
            f"({gain:+.2%} improvement, need >= {min_improvement:.2%}); "
            f"{cov_txt} {'within' if cov_ok else 'outside'} {band}")
    if acc_ok and cov_ok:
        return True, f"promoted: {head}"
    why = []
    if not acc_ok:
        why.append("WRMSSE improvement below threshold")
    if not cov_ok:
        why.append("coverage outside band")
    return False, f"not promoted ({' and '.join(why)}): {head}"


# -- training helpers -------------------------------------------------------------
def unfitted_copy(model):
    """Same configuration as ``model`` (all dataclass fields), fitted state cleared."""
    import copy
    import dataclasses
    fitted = {"boosters": {}, "codes": None, "ev_codes": None, "cutoff_day": None,
              "train_seconds": None, "n_train_rows": None, "interval_scale": None,
              "calibration_info": None, "segmenter": None}
    names = {f.name for f in dataclasses.fields(model)}
    return dataclasses.replace(model, params=copy.deepcopy(model.params),
                               **{k: v for k, v in fitted.items() if k in names})


def fit_and_backtest(cfg: Config, ds: Dataset, T: int, *, template=None, exclude=None):
    """Fit at ``T - H`` and score on ``T-H+1 .. T``. Returns ``(bt_model, WindowResult)``.

    ``exclude`` (``id, d``) drops anomalous item-days from the training targets."""
    from ..evaluation.backtest import evaluate_window
    from ..models.lgbm import ForecastModel
    H = common.horizon(cfg)
    origin = T - H
    model = unfitted_copy(template) if template is not None else ForecastModel.from_config(cfg)
    model.fit(ds.truncate(origin), cutoff=origin, exclude=exclude)
    return model, evaluate_window(model, ds.truncate(T), origin, H)


def register_model(cfg: Config, eng, model, bt_model, metrics: dict, ds: Dataset, *,
                   note: str, set_live: bool, run=None) -> str:
    """Register ``model`` (fitted to its cut-off), keep its backtest twin, sync ``model_versions``."""
    from ..models.registry import Registry
    from ..models.tracking import git_commit
    reg = Registry(cfg)
    run_id = getattr(run, "run_id", None)
    if run is not None and run_id is not None:
        with tempfile.TemporaryDirectory() as tmp:
            model.save(tmp)
            run.log_artifacts(Path(tmp), "model")
    cutoff_date = common.date_of(ds, model.cutoff_day).isoformat()
    version = reg.register(model, cutoff_date=cutoff_date, metrics=metrics, mlflow_run_id=run_id,
                           git_commit=git_commit(), note=note)
    if bt_model is not None:
        bt_model.save(reg.root / version / BACKTEST_DIR)
    if set_live:
        reg.set_live(version)
    common.sync_model_versions(eng, reg)
    return version


def _live_challenger(cfg: Config, reg, version: str, ds: Dataset, origin: int, exclude=None):
    """Model to score for the live side, and a description of what it is."""
    from ..models.lgbm import ForecastModel
    path = reg.root / version
    twin = path / BACKTEST_DIR
    if (twin / "model.json").exists():
        m = ForecastModel.load(twin)
        return m, f"backtest twin of {version} (cut-off d_{m.cutoff_day})"
    live = ForecastModel.load(path)
    if live.cutoff_day is not None and live.cutoff_day <= origin:
        return live, f"{version} artifact (cut-off d_{live.cutoff_day}, out of sample)"
    cutoff = (live.cutoff_day or origin) - common.horizon(cfg)
    m = unfitted_copy(live).fit(ds.truncate(cutoff), cutoff=cutoff, exclude=exclude)
    return m, f"refit of {version} config at d_{cutoff}"


# -- retrain --------------------------------------------------------------------------
def retrain(cfg: Config, force: bool = False, *, ds: Dataset | None = None, day: int | None = None,
            record_run: bool = True) -> dict:
    """Retrain if due (or ``force``); promote the candidate only if it wins.

    ``ds``/``day`` let the daily pipeline retrain as of a specific processed day;
    by default all ingested data is used. Updates ``state["last_retrain_day"]``.
    """
    if not record_run:
        return _retrain(cfg, force, ds, day, None)
    with common.recorded_run(cfg, "retrain") as rec:
        out = _retrain(cfg, force, ds, day, rec)
        rec["message"] = out.get("reason", out.get("status", ""))
        return out


def _retrain(cfg: Config, force: bool, ds: Dataset | None, day: int | None, rec) -> dict:
    from ..data.store import load_dataset, load_state, save_state
    from ..models.registry import Registry
    from ..models.tracking import start_run

    t0 = time.time()
    state = load_state(cfg)
    if ds is None:
        ds = load_dataset(cfg)
    T = int(day or ds.last_day)
    if rec is not None:
        rec["day"] = common.date_of(ds, T)
    every = int(cfg["mlops"]["retrain_every_days"])
    last = state.get("last_retrain_day")
    if not force and last is not None and T - int(last) < every:
        return {"status": "skipped", "reason": f"not due: last retrain d_{last}, every {every} days",
                "day": T}

    eng = common.get_db(cfg)
    reg = Registry(cfg)
    H = common.horizon(cfg)
    origin = T - H
    p = cfg["mlops"]["promotion"]
    live_v = reg.live_version()

    with start_run(cfg, f"retrain-d{T}") as run:
        exclude = ml_hooks.training_exclusions(cfg)
        cand_bt, cand_res = fit_and_backtest(cfg, ds, T, exclude=exclude)
        cand_m = common.metrics_from_window(cand_res)
        risk = ml_hooks.train_stockout_retrain(cfg, ds, T, cand_bt)
        risk_m = ml_hooks.risk_metrics(risk.pop("result", None))
        live_wrmsse, live_desc = None, None
        if live_v is not None:
            from ..evaluation.backtest import evaluate_window
            challenger, live_desc = _live_challenger(cfg, reg, live_v, ds, origin, exclude)
            live_res = evaluate_window(challenger, ds.truncate(T), origin, H)
            live_wrmsse = (live_res.metrics.get("lgbm") or {}).get("wrmsse")
        promoted, reason = promotion_decision(
            cand_m["wrmsse"], live_wrmsse, cand_m["coverage"],
            min_improvement=float(p["min_wrmsse_improvement"]),
            coverage_low=float(p["coverage_low"]), coverage_high=float(p["coverage_high"]))
        reason += f" [scored on d_{origin + 1}..d_{T}"
        reason += f"; live side: {live_desc}]" if live_desc else "]"
        run.log_params({"cutoff_day": T, "window_origin": origin, "live_version": live_v,
                        "force": force})
        run.log_metrics({"candidate_wrmsse": cand_m["wrmsse"], "live_wrmsse": live_wrmsse,
                         "candidate_coverage": cand_m["coverage"], "promoted": float(promoted)})

        candidate_label = f"cand-d{T}"
        new_version = None
        if promoted:
            from ..models.lgbm import ForecastModel
            final = ForecastModel.from_config(cfg).fit(ds.truncate(T), cutoff=T, exclude=exclude)
            cand_m = {**cand_m, **risk_m, "tuned": bool(final.tuned)}
            new_version = register_model(cfg, eng, final, cand_bt, cand_m, ds,
                                         note=f"retrain at d_{T}: {reason}", set_live=True, run=run)
            candidate_label = new_version
        if not promoted and live_v is not None and risk_m:
            reg.update_metrics(live_v, risk_m)
            common.sync_model_versions(eng, reg)
        run.set_tags({"promoted": str(promoted), "version": new_version or ""})
    anomaly = ml_hooks.fit_anomaly_detector(cfg, ds, T)

    common.log_promotion(eng, candidate_version=candidate_label, live_version=live_v,
                         promoted=promoted, reason=reason, candidate_wrmsse=cand_m["wrmsse"],
                         live_wrmsse=live_wrmsse, candidate_coverage=cand_m["coverage"])
    state = load_state(cfg)
    state["last_retrain_day"] = T
    save_state(cfg, state)
    log.info("retrain d_%d: %s", T, reason)
    return {"status": "promoted" if promoted else "kept", "day": T, "promoted": promoted,
            "candidate_version": candidate_label, "live_version_before": live_v,
            "live_version": new_version or live_v, "candidate_wrmsse": cand_m["wrmsse"],
            "live_wrmsse": live_wrmsse, "candidate_coverage": cand_m["coverage"],
            "reason": reason, "stockout": risk, "anomaly": anomaly,
            "excluded_item_days": 0 if exclude is None else int(len(exclude)),
            "seconds": round(time.time() - t0, 2)}
