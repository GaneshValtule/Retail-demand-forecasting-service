"""Optuna (TPE, seeded) inside the rolling backtest.

Objective = mean WRMSSE of the point (Tweedie) model over the backtest folds
(origins ``end_day - k * horizon``). Feature rows of each fold are built and
binned once and reused by every trial. Trial 0 is the current config, so the
gain over defaults is measured on exactly the same folds; trials whose running
mean is worse than the median of earlier trials after a fold are pruned.

Search space (shared tree params; ranges widened to include the defaults):
``num_leaves`` 15-255 (log), ``min_data_in_leaf`` 10-500 (log),
``learning_rate`` 0.01-0.2 (log) with ``num_boost_round`` in
``[rounds/4, rounds]`` (never more trees than the default),
``feature_fraction`` 0.5-1.0, ``lambda_l2`` 1e-3-10 (log),
``tweedie_variance_power`` 1.01-1.6.

Caveat: ``tuned_wrmsse`` is measured on the folds it was selected on, so the
gain is optimistic; use enough folds.
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import optuna

from ..data.dataset import Dataset
from ..models.tracking import git_commit, start_run
from ._common import (fold_origins, lgb_dataset, ml_cfg, model_settings, predict_point,
                      prepare_fold, train_point, write_json)

log = logging.getLogger(__name__)

TREE_PARAMS = ["num_leaves", "min_data_in_leaf", "learning_rate", "feature_fraction", "lambda_l2"]


def _space(defaults: dict, rounds: int) -> dict:
    def rng(lo, hi, d):
        return min(lo, d), max(hi, d)
    return {
        "num_leaves": ("int", *rng(15, 255, defaults["num_leaves"]), True),
        "min_data_in_leaf": ("int", *rng(10, 500, defaults["min_data_in_leaf"]), True),
        "learning_rate": ("float", *rng(0.01, 0.2, defaults["learning_rate"]), True),
        "num_boost_round": ("int", max(10, rounds // 4), rounds, False),
        "feature_fraction": ("float", *rng(0.5, 1.0, defaults["feature_fraction"]), False),
        "lambda_l2": ("float", *rng(1e-3, 10.0, max(defaults["lambda_l2"], 1e-3)), True),
        "tweedie_variance_power": ("float", *rng(1.01, 1.6, defaults["tweedie_variance_power"]), False),
    }


def _suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, (kind, lo, hi, log_) in space.items():
        if kind == "int":
            out[name] = trial.suggest_int(name, int(lo), int(hi), log=log_)
        else:
            out[name] = trial.suggest_float(name, float(lo), float(hi), log=log_)
    return out


def _as_model_params(flat: dict) -> dict:
    """Flat trial params -> ``{"params": {...}, "num_boost_round", "tweedie_variance_power"}``."""
    return {"params": {k: flat[k] for k in TREE_PARAMS},
            "num_boost_round": int(flat["num_boost_round"]),
            "tweedie_variance_power": float(flat["tweedie_variance_power"])}


def tune(cfg, ds: Dataset, end_day: int | None = None, n_trials: int | None = None, *,
         folds: int | None = None, num_boost_round: int | None = None,
         timeout: float | None = None, write: bool = True) -> dict:
    """Tune the shared tree params; writes ``reports/tuning.json`` and logs to MLflow.

    ``folds`` / ``num_boost_round`` (the round budget, default from the config) can be
    lowered for speed; the default-params trial uses the same budget.
    """
    t_start = time.time()
    tc = ml_cfg(cfg, "tuning")
    n_trials = int(n_trials or tc.get("n_trials", 30))
    timeout = timeout if timeout is not None else tc.get("timeout_seconds")
    end_day = int(end_day or ds.last_day)
    folds = int(folds or cfg["backtest"].get("folds", 3))
    H = int(cfg["backtest"].get("horizon", 28))
    ds = ds.truncate(end_day)
    ms = model_settings(cfg)
    rounds = int(num_boost_round or ms["num_boost_round"])
    base_params = dict(ms["params"])
    threads = int(base_params.get("num_threads", 0) or 0)
    max_bin = int(base_params.get("max_bin", 255))
    origins = fold_origins(end_day, folds, H)

    t0 = time.time()
    cache = []
    for origin in origins:
        f = prepare_fold(cfg, ds, origin, H)
        data = lgb_dataset(f.train, f.feats, max_bin)
        data.construct()
        cache.append({"origin": origin, "data": data, "X": f.test[f.feats], "on_sale": f.on_sale,
                      "y": f.y, "scorer": f.scorer, "n": f.n_series})
        del f
    prep_secs = time.time() - t0

    defaults = {k: base_params[k] for k in TREE_PARAMS}
    defaults.update({"num_boost_round": rounds, "tweedie_variance_power": ms["tweedie_variance_power"]})
    space = _space(defaults, rounds)

    def run_params(flat: dict, trial: optuna.Trial | None = None) -> float:
        params = {**base_params, **{k: flat[k] for k in TREE_PARAMS}}
        scores = []
        for step, c in enumerate(cache):
            b = train_point(c["data"], params, flat["num_boost_round"],
                            flat["tweedie_variance_power"], ms["seed"])
            pred = predict_point(b, c["X"], c["on_sale"], threads).reshape(c["n"], H)
            scores.append(c["scorer"].score(c["y"], pred)[0])
            if trial is not None:
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
        return float(np.mean(scores))

    def objective(trial: optuna.Trial) -> float:
        flat = _suggest(trial, space)
        t = time.time()
        v = run_params(flat, trial)
        trial.set_user_attr("seconds", round(time.time() - t, 2))
        return v

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=int(cfg["model"]["seed"])),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
        study_name="lgbm-point-wrmsse")
    study.enqueue_trial(defaults)
    study.optimize(objective, n_trials=n_trials, timeout=timeout)

    trials = [{"number": t.number, "state": t.state.name, "value": t.value, "params": t.params,
               "seconds": t.user_attrs.get("seconds")} for t in study.trials]
    first = study.trials[0]
    if first.value is None:  # default trial cannot be pruned (it runs first) but be safe
        default_wrmsse = run_params(defaults)
    else:
        default_wrmsse = float(first.value)
    best = study.best_trial
    tuned_wrmsse = float(best.value)
    best_flat = {**defaults, **best.params}
    gain = 100.0 * (1 - tuned_wrmsse / default_wrmsse) if default_wrmsse else None
    result = {
        "best_params": _as_model_params(best_flat),
        "default_params": _as_model_params(defaults),
        "default_wrmsse": default_wrmsse, "tuned_wrmsse": tuned_wrmsse, "gain_pct": gain,
        "best_is_default": best.number == first.number,
        "n_trials": len(study.trials),
        "n_complete": sum(t.state.name == "COMPLETE" for t in study.trials),
        "n_pruned": sum(t.state.name == "PRUNED" for t in study.trials),
        "folds": folds, "origins": origins, "horizon": H, "end_day": end_day,
        "num_boost_round_budget": rounds, "n_series": int(ds.n_series),
        "sampler": f"TPE(seed={int(cfg['model']['seed'])})", "pruner": "MedianPruner(n_startup_trials=5)",
        "objective": "mean point-model WRMSSE over rolling backtest folds",
        "search_space": {k: list(v) for k, v in space.items()},
        "prep_seconds": round(prep_secs, 2), "seconds": round(time.time() - t_start, 2),
        "trials": trials, "git_commit": git_commit(),
        "note": "tuned_wrmsse is measured on the folds used for selection (optimistic)",
    }
    if write:
        write_json(cfg.paths.reports / "tuning.json", result)
    with start_run(cfg, "tuning") as run:
        run.log_params({**{f"best_{k}": v for k, v in best_flat.items()}, "n_trials": n_trials,
                        "folds": folds, "end_day": end_day, "num_boost_round_budget": rounds})
        run.log_metrics({"default_wrmsse": default_wrmsse, "tuned_wrmsse": tuned_wrmsse,
                         "gain_pct": gain, "seconds": result["seconds"]})
        run.set_tags({"stage": "tuning", "data_cutoff_day": str(end_day)})
    log.info("tuning: %d trials, WRMSSE default %.4f -> tuned %.4f (%.2f%% gain) in %.0fs",
             len(study.trials), default_wrmsse, tuned_wrmsse, gain or 0.0, result["seconds"])
    return result


def load_tuned_params(cfg) -> dict | None:
    """Best params from ``reports/tuning.json`` as
    ``{"params": {...}, "num_boost_round", "tweedie_variance_power"}`` or None."""
    p = cfg.paths.reports / "tuning.json"
    if not p.exists():
        return None
    try:
        best = json.loads(p.read_text(encoding="utf-8")).get("best_params")
    except (OSError, ValueError):
        log.warning("could not read %s", p)
        return None
    if not best or "params" not in best:
        return None
    return best
