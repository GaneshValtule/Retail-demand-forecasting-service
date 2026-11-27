"""Kaggle download: credential checks only (no network)."""
from __future__ import annotations

import pytest

from retail_forecast.data import download
from retail_forecast.data.download import (KaggleCredentialsError, KaggleRulesError,
                                           credentials_source, download_m5)

ENV = ["KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN", "KAGGLE_CONFIG_DIR", "XDG_CONFIG_HOME"]


@pytest.fixture
def no_creds(monkeypatch, tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    for k in ENV:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    return home


def test_missing_credentials_raises_clear_error(cfg, no_creds):
    assert credentials_source() is None
    with pytest.raises(KaggleCredentialsError) as err:
        download_m5(cfg)
    msg = str(err.value)
    assert "kaggle.json" in msg and "KAGGLE_USERNAME" in msg and "rules" in msg
    assert not (cfg.paths.m5_dir / "calendar.csv").exists()


def test_credentials_sources(no_creds, monkeypatch):
    (no_creds / ".kaggle").mkdir()
    (no_creds / ".kaggle" / "kaggle.json").write_text('{"username": "u", "key": "k"}')
    assert credentials_source().endswith("kaggle.json")
    monkeypatch.setenv("KAGGLE_USERNAME", "u")
    monkeypatch.setenv("KAGGLE_KEY", "k")
    assert credentials_source() == "KAGGLE_USERNAME/KAGGLE_KEY"


def test_existing_files_skip_download(cfg, no_creds):
    cfg.paths.m5_dir.mkdir(parents=True)
    for f in download.FILES:
        (cfg.paths.m5_dir / f).write_text("x")
    assert download_m5(cfg) == cfg.paths.m5_dir  # no credentials needed


def test_http_errors_are_translated():
    class Resp:
        status_code = 403

    exc = Exception("boom")
    exc.response = Resp()
    assert isinstance(download._translate(exc, "calendar.csv"), KaggleRulesError)
    Resp.status_code = 401
    assert isinstance(download._translate(exc, "calendar.csv"), KaggleCredentialsError)
