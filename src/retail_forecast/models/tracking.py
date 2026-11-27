"""MLflow experiment tracking. A no-op when MLFLOW_TRACKING_URI is not set."""
from __future__ import annotations

import contextlib
import logging
import os
import subprocess
from pathlib import Path

from ..config import PROJECT_ROOT, Config

log = logging.getLogger(__name__)


def git_commit() -> str:
    env = os.environ.get("GIT_COMMIT")
    if env:
        return env
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "unknown"


class _NullRun:
    run_id = None

    def log_params(self, params: dict) -> None: ...
    def log_metrics(self, metrics: dict) -> None: ...
    def set_tags(self, tags: dict) -> None: ...
    def log_artifacts(self, path: Path, artifact_path: str | None = None) -> None: ...


class _MlflowRun:
    def __init__(self, mlflow, run):
        self._mlflow = mlflow
        self.run_id = run.info.run_id

    def log_params(self, params: dict) -> None:
        self._mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict) -> None:
        clean = {k: float(v) for k, v in metrics.items()
                 if v is not None and v == v}  # drop None / NaN
        self._mlflow.log_metrics(clean)

    def set_tags(self, tags: dict) -> None:
        self._mlflow.set_tags(tags)

    def log_artifacts(self, path: Path, artifact_path: str | None = None) -> None:
        try:
            self._mlflow.log_artifacts(str(path), artifact_path)
        except Exception:
            log.exception("could not log artifacts to MLflow")


@contextlib.contextmanager
def start_run(cfg: Config, name: str, experiment: str = "retail-forecast"):
    if not cfg.mlflow_uri:
        yield _NullRun()
        return
    try:
        import mlflow
        mlflow.set_tracking_uri(cfg.mlflow_uri)
        # A step inside another run (e.g. the stockout classifier inside bootstrap/retrain)
        # becomes a child run of it instead of failing with "Run ... is already active".
        nested = mlflow.active_run() is not None
        if not nested:
            mlflow.set_experiment(experiment)
        ctx = mlflow.start_run(run_name=name, nested=nested)
    except Exception:
        log.exception("MLflow unavailable; continuing without tracking")
        yield _NullRun()
        return
    with ctx as run:
        r = _MlflowRun(mlflow, run)
        r.set_tags({"git_commit": git_commit()})
        yield r
