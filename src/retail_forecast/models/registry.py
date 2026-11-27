"""Model registry: versioned model directories plus a pointer to the live one.

Each version lives in ``registry/vNNNN/`` with the boosters and a
``version.json`` holding cut-off, metrics, git commit and MLflow run id, so any
forecast can be traced back to the model and data that produced it. When
MLflow is configured, versions are mirrored to the MLflow model registry and
the live one carries the ``champion`` alias.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

from ..config import Config
from ..storage import mirror
from .lgbm import ForecastModel

log = logging.getLogger(__name__)
MLFLOW_MODEL_NAME = "retail-forecast-lgbm"


class Registry:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.root = cfg.paths.registry
        self.root.mkdir(parents=True, exist_ok=True)

    def _live_file(self) -> Path:
        return self.root / "live.json"

    def versions(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("v*/version.json")):
            out.append(json.loads(p.read_text(encoding="utf-8")))
        return out

    def get(self, version: str) -> dict:
        return json.loads((self.root / version / "version.json").read_text(encoding="utf-8"))

    def live_version(self) -> str | None:
        f = self._live_file()
        if not f.exists():
            return None
        return json.loads(f.read_text(encoding="utf-8"))["version"]

    def load(self, version: str | None = None) -> tuple[ForecastModel, dict]:
        version = version or self.live_version()
        if version is None:
            raise LookupError("no live model - run `bootstrap` or `retrain` first")
        return ForecastModel.load(self.root / version), self.get(version)

    def register(self, model: ForecastModel, *, cutoff_date: str, metrics: dict,
                 mlflow_run_id: str | None, git_commit: str, note: str = "") -> str:
        existing = [int(v["version"][1:]) for v in self.versions()]
        version = f"v{(max(existing) + 1) if existing else 1:04d}"
        path = self.root / version
        model.save(path)
        info = {
            "version": version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cutoff_day": model.cutoff_day, "cutoff_date": cutoff_date,
            "metrics": metrics, "mlflow_run_id": mlflow_run_id, "git_commit": git_commit,
            "n_train_rows": model.n_train_rows, "train_seconds": model.train_seconds,
            "note": note,
        }
        (path / "version.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        mirror(self.cfg, path, f"models/{version}")
        self._mlflow_register(version, mlflow_run_id, path)
        return version

    def update_metrics(self, version: str, extra: dict) -> dict:
        """Merge ``extra`` into a version's stored metrics (e.g. a retrained risk classifier)."""
        path = self.root / version / "version.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["metrics"] = {**(info.get("metrics") or {}), **extra}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=2), encoding="utf-8")
        tmp.replace(path)
        return info

    def set_live(self, version: str) -> None:
        f = self._live_file()
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": version,
                                   "since": datetime.now(timezone.utc).isoformat(timespec="seconds")}),
                       encoding="utf-8")
        tmp.replace(f)
        mirror(self.cfg, f, "models/live.json")
        self._mlflow_alias(version)
        log.info("live model is now %s", version)

    # -- MLflow model registry mirror (best effort) -----------------------
    def _client(self):
        if not self.cfg.mlflow_uri:
            return None
        try:
            import mlflow
            mlflow.set_tracking_uri(self.cfg.mlflow_uri)
            return mlflow.MlflowClient()
        except Exception:
            return None

    def _mlflow_register(self, version: str, run_id: str | None, path: Path) -> None:
        client = self._client()
        if client is None or run_id is None:
            return
        try:
            try:
                client.create_registered_model(MLFLOW_MODEL_NAME)
            except Exception:
                pass  # already exists
            mv = client.create_model_version(MLFLOW_MODEL_NAME, source=f"runs:/{run_id}/model",
                                             run_id=run_id, tags={"registry_version": version})
            info = json.loads((path / "version.json").read_text(encoding="utf-8"))
            info["mlflow_model_version"] = mv.version
            (path / "version.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        except Exception:
            log.warning("could not register %s in MLflow model registry", version, exc_info=True)

    def _mlflow_alias(self, version: str) -> None:
        client = self._client()
        if client is None:
            return
        try:
            mv = self.get(version).get("mlflow_model_version")
            if mv:
                client.set_registered_model_alias(MLFLOW_MODEL_NAME, "champion", mv)
        except Exception:
            log.warning("could not set MLflow champion alias", exc_info=True)
