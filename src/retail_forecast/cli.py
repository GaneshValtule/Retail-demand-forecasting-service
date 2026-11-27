"""Command line entry point: ``python -m retail_forecast <cmd>`` or ``rf <cmd>``.

Commands are thin wrappers; heavy modules are imported inside each handler so
``--help`` stays fast and a missing optional layer only breaks its own command.
Results are printed as JSON on stdout, logs go to stderr.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import sys
import time

log = logging.getLogger("retail_forecast.cli")


def _setup_logging(level: str) -> None:
    root = logging.getLogger()
    if getattr(_setup_logging, "_done", False):
        root.setLevel(level)
        return
    logging.basicConfig(level=level, stream=sys.stderr,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    for noisy in ("urllib3", "botocore", "boto3", "s3transfer", "alembic", "git", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    _setup_logging._done = True


def _cfg():
    from .config import load_config
    return load_config()


@contextlib.contextmanager
def _pipeline_lock(cfg):
    """Exclusive lock on ``$RF_DATA_DIR/.pipeline.lock`` for commands that change live state.

    supercronic never overlaps its own ticks, but a manual ``tick``/``retrain``/``bootstrap``
    (``docker compose exec scheduler ...``) could otherwise run at the same time as the
    cron tick and both would advance ``state.json`` and the inventory. Waits for the holder.
    """
    try:
        import fcntl
    except ImportError:  # not on POSIX: no locking
        yield
        return
    cfg.paths.root.mkdir(parents=True, exist_ok=True)
    with open(cfg.paths.root / ".pipeline.lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.info("another pipeline command is running; waiting for it to finish")
            fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


# export-snapshot is locked too, so it never reads a half-processed day.
LOCKED_COMMANDS = {"prepare", "bootstrap", "release-day", "daily", "tick", "retrain",
                   "export-snapshot"}


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


# -- handlers ---------------------------------------------------------------------
def cmd_download(args) -> dict:
    from .data.download import DownloadError, download_m5
    try:
        return {"m5_dir": str(download_m5(_cfg(), force=args.force))}
    except DownloadError as exc:  # credentials / rules not accepted / network: readable message
        raise SystemExit(f"download failed: {exc}") from exc


def cmd_synth(args) -> dict:
    from .data import synthetic
    cfg = _cfg()
    stores = args.stores.split(",") if args.stores else None
    out = synthetic.generate(cfg.paths.m5_dir, n_days=args.days, items_per_dept=args.items_per_dept,
                             stores=stores, seed=args.seed)
    return {"m5_dir": str(out), "days": args.days, "items_per_dept": args.items_per_dept,
            "stores": stores}


def cmd_prepare(args) -> dict:
    from .data.store import prepare
    return prepare(_cfg())


def cmd_backtest(args) -> dict:
    from .data.store import load_dataset
    from .evaluation.backtest import run_backtest
    cfg = _cfg()
    res = run_backtest(cfg, load_dataset(cfg), folds=args.folds)
    return {k: v for k, v in res.items() if k != "folds"} | {"n_folds": len(res.get("folds", []))}


def cmd_error_analysis(args) -> dict:
    from .data.store import load_dataset
    from .evaluation.error_analysis import run_error_analysis
    cfg = _cfg()
    path = run_error_analysis(cfg, load_dataset(cfg), predictions_path=args.predictions)
    return {"report": str(path)}


def cmd_simulate(args) -> dict:
    from .data.store import load_dataset, load_state
    from .decision.simulate import frontier, simulate
    cfg = _cfg()
    state = load_state(cfg)
    ds_full = load_dataset(cfg, include_holdout=True)
    start = state["history_end"]
    n_days = args.days or (ds_full.last_day - start)
    if args.frontier:
        mults = [float(x) for x in args.multipliers.split(",")] if args.multipliers else None
        res = frontier(cfg, ds_full, start_day=start, n_days=n_days, multipliers=mults)
        return {k: v for k, v in res.items() if k != "points"}
    return simulate(cfg, ds_full, start_day=start, n_days=n_days)  # small dict; daily rows -> csv


def cmd_bootstrap(args) -> dict:
    from .pipeline.bootstrap import bootstrap
    return bootstrap(_cfg())


def cmd_release_day(args) -> dict:
    from .data.feed import release_next_day
    return {"released": release_next_day(_cfg())}


def cmd_daily(args) -> dict:
    from .pipeline.daily import run_daily
    return _summarise_daily(run_daily(_cfg()))


def cmd_tick(args) -> dict:
    from .pipeline.daily import tick
    cfg = _cfg()
    runs = []
    t0 = time.time()
    for _ in range(max(1, args.days)):
        t = time.time()
        out = tick(cfg)
        runs.append(_summarise_daily(out) | {"seconds": round(time.time() - t, 2)})
        if out.get("released") is None and not out["processed"]:
            log.info("feed exhausted, stopping")
            break
    return {"ticks": runs, "seconds": round(time.time() - t0, 2)}


def _summarise_daily(out: dict) -> dict:
    s = {k: out.get(k) for k in ("released", "ingested", "rejected", "processed", "seconds")
         if k in out}
    s["retrain"] = [{k: r.get(k) for k in ("day", "status", "reason")} for r in out.get("retrain", [])]
    s["monitoring"] = out["days"][-1].get("monitoring") if out.get("days") else None
    return s


def cmd_retrain(args) -> dict:
    from .pipeline.retrain import retrain
    return retrain(_cfg(), force=args.force)


# -- v2 ML commands ---------------------------------------------------------------
def _ml_dataset(cfg, holdout: bool):
    from .data.store import load_dataset
    return load_dataset(cfg, include_holdout=holdout)


def cmd_segment(args) -> dict:
    from .ml._common import write_json
    from .ml.segmentation import Segmenter, per_segment_experiment, segment_frame
    cfg = _cfg()
    ds = _ml_dataset(cfg, False)
    seg = Segmenter.from_config(cfg).fit(ds.sales)
    frame = segment_frame(ds, seg)
    cfg.paths.reports.mkdir(parents=True, exist_ok=True)
    frame.to_csv(cfg.paths.reports / "segments.csv", index=False)
    write_json(cfg.paths.reports / "segmenter.json", seg.to_dict())
    out = {"day": ds.last_day, "profile": seg.profile(),
           "report": str(cfg.paths.reports / "segments.csv")}
    if args.experiment:
        res = per_segment_experiment(cfg, ds, folds=args.folds, num_boost_round=args.rounds)
        out["experiment"] = {"mean": res["mean"], "winner": res["winner"],
                             "report": str(cfg.paths.reports / "segmentation.md")}
    return out


def cmd_anomalies(args) -> dict:
    from .ml.anomaly import AnomalyDetector
    cfg = _cfg()
    ds = _ml_dataset(cfg, args.holdout)
    d = int(args.day or ds.last_day)
    det = AnomalyDetector.from_config(cfg).fit(ds, d - 1)
    items = det.score_day(ds, d)
    stores = det.score_store_days(ds, d)
    flagged = items[items["is_anomaly"]].sort_values("score", ascending=False)
    cols = ["id", "store_id", "item_id", "score", "sales", "expected"]
    return {"day": d, "date": str(ds.date_of(d))[:10], "threshold": det.threshold,
            "n_items": int(len(items)), "n_flagged": int(len(flagged)),
            "flagged": flagged[cols].head(args.top).to_dict(orient="records"),
            "store_days": stores.to_dict(orient="records")}


def cmd_stockout(args) -> dict:
    from .ml.stockout import train_and_evaluate
    cfg = _cfg()
    ds = _ml_dataset(cfg, args.holdout)
    _, res = train_and_evaluate(cfg, ds, args.end_day, panel_days=args.panel_days,
                                stride=args.stride, folds=args.folds)
    return {k: res.get(k) for k in ("mean", "positive_rate", "n_rows", "panel_days", "timings",
                                    "lgbm_beats_logreg_pr_auc", "artifact")}


def cmd_tune(args) -> dict:
    from .ml.tuning import tune
    cfg = _cfg()
    ds = _ml_dataset(cfg, False)
    res = tune(cfg, ds, n_trials=args.trials, folds=args.folds, num_boost_round=args.rounds,
               timeout=args.timeout)
    return {k: v for k, v in res.items() if k not in ("trials", "search_space")}


def cmd_init_db(args) -> dict:
    from . import db
    cfg = _cfg()
    eng = db.get_engine(cfg.database_url)
    db.init_db(eng)
    return {"database": eng.url.render_as_string(hide_password=True),
            "tables": sorted(db.metadata.tables)}


def cmd_export_snapshot(args) -> dict:
    from .snapshot import SnapshotError, export_snapshot
    stores = [s for part in (args.stores or []) for s in part.split(",") if s] or None
    try:
        res = export_snapshot(_cfg(), args.out, stores=stores, git_commit=args.git_commit)
    except SnapshotError as exc:
        raise SystemExit(f"export-snapshot failed: {exc}") from exc
    return res


def cmd_serve(args) -> None:
    import uvicorn
    uvicorn.run("retail_forecast.api.main:app", host=args.host, port=args.port,
                reload=args.reload, log_level=args.log_level.lower())


# -- parser --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rf", description="Retail demand forecasting service")
    p.add_argument("--log-level", default=os.environ.get("RF_LOG_LEVEL", "INFO"),
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    sub = p.add_subparsers(dest="cmd", required=True, metavar="<command>")

    def add(name, fn, help_):
        sp = sub.add_parser(name, help=help_, description=help_)
        sp.set_defaults(func=fn)
        return sp

    sp = add("download", cmd_download, "download the M5 csvs from Kaggle into RF_RAW_DIR")
    sp.add_argument("--force", action="store_true", help="download again even if the files exist")
    sp = add("synth", cmd_synth, "generate a synthetic dataset in M5 format into RF_RAW_DIR")
    sp.add_argument("--days", type=int, default=900, help="sales days (default 900)")
    sp.add_argument("--items-per-dept", type=int, default=8)
    sp.add_argument("--stores", default=None, help="comma list, e.g. CA_1,TX_1 (default all)")
    sp.add_argument("--seed", type=int, default=0)
    add("prepare", cmd_prepare, "split history / hold-out and write processed storage")
    sp = add("backtest", cmd_backtest, "rolling-origin backtest of LightGBM vs baselines")
    sp.add_argument("--folds", type=int, default=None)
    sp = add("error-analysis", cmd_error_analysis, "error breakdown of the backtest predictions")
    sp.add_argument("--predictions", default=None, help="backtest predictions parquet")
    sp = add("simulate", cmd_simulate, "replay the hold-out with the reorder rule (LightGBM vs baseline)")
    sp.add_argument("--days", type=int, default=None, help="days to simulate (default: whole hold-out)")
    sp.add_argument("--frontier", action="store_true",
                    help="like-for-like: trace stockout days vs inventory for both policies by scaling "
                         "the order-up-to level (reports/simulation_frontier.{json,csv})")
    sp.add_argument("--multipliers", default=None,
                    help="comma list of safety multipliers (default 0.8,0.9,1,1.1,1.25,1.5,1.75,2)")
    add("bootstrap", cmd_bootstrap, "start the live system: tables, first model, inventory, forecast")
    add("release-day", cmd_release_day, "move the next held-back day into the feed inbox")
    add("daily", cmd_daily, "ingest the inbox and process every new day")
    sp = add("tick", cmd_tick, "release one day and run the daily pipeline (repeat with --days)")
    sp.add_argument("--days", type=int, default=1, help="number of ticks to run")
    sp = add("retrain", cmd_retrain, "train a candidate and promote it if it beats the live model")
    sp.add_argument("--force", action="store_true", help="retrain even if not due")
    sp = add("segment", cmd_segment, "K-means demand segments (+ per-segment vs global experiment)")
    sp.add_argument("--experiment", action="store_true",
                    help="also backtest one model per segment vs the global model")
    sp.add_argument("--folds", type=int, default=None)
    sp.add_argument("--rounds", type=int, default=None, help="boosting rounds (default: config)")
    sp = add("anomalies", cmd_anomalies, "Isolation-Forest anomaly scores for one day")
    sp.add_argument("--day", type=int, default=None, help="day number d (default: last day)")
    sp.add_argument("--holdout", action="store_true", help="include held-back days (offline)")
    sp.add_argument("--top", type=int, default=50, help="flagged rows to print")
    sp = add("stockout", cmd_stockout, "train and evaluate the stockout-risk classifier")
    sp.add_argument("--end-day", type=int, default=None)
    sp.add_argument("--panel-days", type=int, default=None)
    sp.add_argument("--stride", type=int, default=None)
    sp.add_argument("--folds", type=int, default=None)
    sp.add_argument("--holdout", action="store_true", help="include held-back days (offline)")
    sp = add("tune", cmd_tune, "Optuna tuning of the LightGBM params inside the rolling backtest")
    sp.add_argument("--trials", type=int, default=None)
    sp.add_argument("--folds", type=int, default=None)
    sp.add_argument("--rounds", type=int, default=None, help="round budget (default: config)")
    sp.add_argument("--timeout", type=float, default=None, help="seconds (default: config)")
    add("init-db", cmd_init_db, "create the database tables")
    sp = add("export-snapshot", cmd_export_snapshot,
             "write every dashboard API response as static JSON (static snapshot site)")
    sp.add_argument("--out", required=True, help="output directory (replaced atomically)")
    sp.add_argument("--stores", nargs="+", default=None,
                    help="stores to export, e.g. CA_1 TX_1 or CA_1,TX_1 (default: all in the DB)")
    sp.add_argument("--git-commit", default=None,
                    help="commit recorded in snapshot.json (default: $GIT_COMMIT or git rev-parse)")
    sp = add("serve", cmd_serve, "run the API with uvicorn")
    sp.add_argument("--host", default="0.0.0.0")
    sp.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    sp.add_argument("--reload", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.log_level)
    t0 = time.time()
    # stdout carries only the JSON result: libraries that print (MLflow's "View run ..."
    # lines, Optuna) go to stderr with the logs.
    with contextlib.redirect_stdout(sys.stderr):
        if args.cmd in LOCKED_COMMANDS:
            with _pipeline_lock(_cfg()):
                result = args.func(args)
        else:
            result = args.func(args)
    if result is not None:
        _print(result)
        log.info("%s finished in %.1fs", args.cmd, time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
