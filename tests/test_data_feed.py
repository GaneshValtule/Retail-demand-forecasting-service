"""Simulated live feed: release -> ingest -> load, rejection, exhaustion, S3 mirror."""
from __future__ import annotations

import sys
import types

import numpy as np
import pandas as pd

from retail_forecast.config import load_config
from retail_forecast.data import synthetic
from retail_forecast.data.feed import ingest_inbox, release_next_day
from retail_forecast.data.store import load_dataset, load_state, prepare
from retail_forecast.storage import mirror


def test_release_then_ingest_appends_one_day(prepared, ds, ds_full):
    h = load_state(prepared)["history_end"]
    assert release_next_day(prepared) == h + 1
    state = load_state(prepared)
    assert state["last_released"] == h + 1 and state["last_ingested"] == h
    assert (prepared.paths.feed_inbox / f"d_{h + 1:04d}.csv").exists()
    assert not (prepared.paths.holdout / f"d_{h + 1:04d}.csv").exists()

    out = ingest_inbox(prepared)
    assert len(out) == 1 and out[0].ok and out[0].d == h + 1 and out[0].errors == []
    assert load_state(prepared)["last_ingested"] == h + 1
    assert (prepared.paths.raw / f"d_{h + 1:04d}.csv").exists()
    assert not list(prepared.paths.feed_inbox.iterdir())

    grown = load_dataset(prepared)
    assert grown.last_day == ds.last_day + 1
    np.testing.assert_array_equal(grown.sales[:, :-1], ds.sales)
    np.testing.assert_array_equal(grown.sales[:, -1], ds_full.sales[:, h])
    # include_holdout still yields the full truth once days are ingested
    np.testing.assert_array_equal(load_dataset(prepared, include_holdout=True).sales, ds_full.sales)

    assert ingest_inbox(prepared) == []  # empty inbox is a no-op


def test_several_days_ingested_in_order(prepared, ds_full):
    h = load_state(prepared)["history_end"]
    for _ in range(3):
        release_next_day(prepared)
    out = ingest_inbox(prepared)
    assert [o.d for o in out] == [h + 1, h + 2, h + 3] and all(o.ok for o in out)
    ds = load_dataset(prepared)
    assert ds.last_day == h + 3
    np.testing.assert_array_equal(ds.sales, ds_full.sales[:, :h + 3])


def test_rejected_file_goes_to_rejected_and_state_holds(prepared, ds):
    h = load_state(prepared)["history_end"]
    d = release_next_day(prepared)
    path = prepared.paths.feed_inbox / f"d_{d:04d}.csv"
    feed = pd.read_csv(path, dtype={"id": str})
    feed.loc[0, "sales"] = -1
    feed.to_csv(path, index=False)

    out = ingest_inbox(prepared)
    assert len(out) == 1 and not out[0].ok and out[0].d == d
    assert any("negative" in e for e in out[0].errors)
    assert (prepared.paths.rejected / path.name).exists() and not path.exists()
    assert not (prepared.paths.raw / path.name).exists()
    assert load_state(prepared)["last_ingested"] == h
    assert load_dataset(prepared).last_day == ds.last_day

    # the next day cannot skip over the gap ...
    release_next_day(prepared)
    out = ingest_inbox(prepared)
    assert not out[0].ok and "missing date" in out[0].errors[0]
    # ... until a corrected file for the rejected day arrives
    feed.loc[0, "sales"] = 0
    feed.to_csv(path, index=False)
    assert ingest_inbox(prepared)[0].ok
    assert load_state(prepared)["last_ingested"] == h + 1


def test_unreadable_file_is_rejected(prepared):
    bad = prepared.paths.feed_inbox / "d_9999.csv"
    bad.write_bytes(b"\x00\x01garbage\n\"unterminated")
    out = ingest_inbox(prepared)
    assert len(out) == 1 and not out[0].ok and out[0].d is None
    assert (prepared.paths.rejected / bad.name).exists()


def test_feed_exhaustion_returns_none(cfg):
    synthetic.generate(cfg.paths.m5_dir, n_days=60, items_per_dept=1, seed=2)
    small = load_config(overrides={"data": {"stores": ["CA_1"], "holdout_days": 3}})
    prepare(small)
    assert [release_next_day(small) for _ in range(3)] == [58, 59, 60]
    assert release_next_day(small) is None
    assert load_state(small)["last_released"] == 60
    assert all(o.ok for o in ingest_inbox(small))
    assert load_dataset(small).last_day == 60
    assert release_next_day(small) is None


def _fake_boto3(monkeypatch, fail=False):
    calls = []

    class Client:
        def upload_file(self, filename, bucket, key):
            if fail:
                raise RuntimeError("network down")
            calls.append((filename, bucket, key))

    module = types.SimpleNamespace(client=lambda name: Client())
    monkeypatch.setitem(sys.modules, "boto3", module)
    return calls


def test_mirror_is_noop_without_bucket(cfg, tmp_path, monkeypatch):
    calls = _fake_boto3(monkeypatch)
    f = tmp_path / "x.csv"
    f.write_text("a")
    assert cfg.s3_bucket is None
    mirror(cfg, f, "raw/x.csv")
    assert calls == []


def test_mirror_uploads_files_and_dirs(cfg, tmp_path, monkeypatch):
    calls = _fake_boto3(monkeypatch)
    cfg.s3_bucket = "bucket"
    f = tmp_path / "x.csv"
    f.write_text("a")
    (tmp_path / "model" / "sub").mkdir(parents=True)
    (tmp_path / "model" / "sub" / "m.txt").write_text("m")
    mirror(cfg, f, "raw/x.csv")
    mirror(cfg, tmp_path / "model", "registry/v0001")
    assert [c[1:] for c in calls] == [("bucket", "retail-forecast/raw/x.csv"),
                                      ("bucket", "retail-forecast/registry/v0001/sub/m.txt")]


def test_mirror_failure_does_not_raise(cfg, tmp_path, monkeypatch):
    _fake_boto3(monkeypatch, fail=True)
    cfg.s3_bucket = "bucket"
    f = tmp_path / "x.csv"
    f.write_text("a")
    mirror(cfg, f, "raw/x.csv")  # logged, not raised
