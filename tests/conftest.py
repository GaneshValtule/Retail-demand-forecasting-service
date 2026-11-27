"""Shared fixtures: a tiny synthetic M5 dataset prepared in a temp directory."""
from __future__ import annotations

import pytest

from retail_forecast.config import load_config
from retail_forecast.data import synthetic
from retail_forecast.data.store import load_dataset, prepare


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    monkeypatch.setenv("RF_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("RF_RAW_DIR", str(tmp_path / "m5"))
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{(tmp_path / 'test.db').as_posix()}")
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    monkeypatch.delenv("S3_BUCKET", raising=False)
    monkeypatch.delenv("RF_STORES", raising=False)
    return load_config(overrides={
        "data": {"stores": ["CA_1", "TX_1"], "holdout_days": 60},
        "model": {"num_boost_round": 30, "params": {"num_threads": 2}},
        "features": {"train_window_days": 365},
    })


@pytest.fixture
def prepared(cfg):
    synthetic.generate(cfg.paths.m5_dir, n_days=700, items_per_dept=4, seed=0)
    prepare(cfg)
    return cfg


@pytest.fixture
def ds(prepared):
    return load_dataset(prepared)


@pytest.fixture
def ds_full(prepared):
    return load_dataset(prepared, include_holdout=True)
