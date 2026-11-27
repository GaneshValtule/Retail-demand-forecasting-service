"""Configuration loading.

The YAML file holds modelling settings. Paths, the database URL and the
tracking URI come from environment variables so the same image runs locally,
in CI and on AWS.
"""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "config.yaml"


@dataclass
class Paths:
    root: Path
    m5_dir: Path

    @property
    def raw(self) -> Path:  # validated daily feed files land here
        return self.root / "raw"

    @property
    def feed_inbox(self) -> Path:  # simulated upstream drop zone
        return self.root / "feed" / "inbox"

    @property
    def holdout(self) -> Path:  # days not yet released
        return self.root / "feed" / "holdout"

    @property
    def rejected(self) -> Path:
        return self.root / "feed" / "rejected"

    @property
    def processed(self) -> Path:
        return self.root / "processed"

    @property
    def sales_dir(self) -> Path:  # parquet dataset: base file + one part per day
        return self.processed / "sales"

    @property
    def artifacts(self) -> Path:
        return self.root / "artifacts"

    @property
    def registry(self) -> Path:
        return self.artifacts / "registry"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def state_file(self) -> Path:
        return self.root / "state.json"

    def ensure(self) -> None:
        for p in [self.raw, self.feed_inbox, self.holdout, self.rejected,
                  self.processed, self.sales_dir, self.artifacts, self.registry,
                  self.reports]:
            p.mkdir(parents=True, exist_ok=True)


@dataclass
class Config:
    raw: dict[str, Any]
    paths: Paths
    database_url: str
    mlflow_uri: str | None
    s3_bucket: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def stores(self) -> list[str] | None:
        return self.raw["data"].get("stores")

    @property
    def horizon(self) -> int:
        return int(self.raw["backtest"]["horizon"])

    @property
    def seed(self) -> int:
        return int(self.raw["model"]["seed"])


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> Config:
    path = Path(path or os.environ.get("RF_CONFIG", DEFAULT_CONFIG))
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    if overrides:
        raw = _deep_update(raw, overrides)

    root = Path(os.environ.get("RF_DATA_DIR", raw["data"]["root"]))
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    m5 = Path(os.environ.get("RF_RAW_DIR", raw["data"]["m5_dir"]))
    if not m5.is_absolute():
        m5 = PROJECT_ROOT / m5

    stores_env = os.environ.get("RF_STORES")
    if stores_env:
        raw["data"]["stores"] = None if stores_env.lower() == "all" else stores_env.split(",")

    db_url = os.environ.get("DATABASE_URL", f"sqlite:///{(root / 'forecast.db').as_posix()}")
    return Config(
        raw=raw,
        paths=Paths(root=root, m5_dir=m5),
        database_url=db_url,
        mlflow_uri=os.environ.get("MLFLOW_TRACKING_URI"),
        s3_bucket=os.environ.get("S3_BUCKET") or None,
    )
