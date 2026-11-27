"""export-snapshot: static JSON files equal to the live API responses."""
from __future__ import annotations

import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from retail_forecast import cli, db
from retail_forecast.api import main as api
from retail_forecast.pipeline.bootstrap import bootstrap
from retail_forecast.snapshot import SnapshotError, export_snapshot


def _api_bytes(cfg, path: str, params: dict | None = None) -> bytes:
    """The body the live API returns for this request (fresh cache, same DB)."""
    api.cache.clear()
    api.app.dependency_overrides[api.get_engine_dep] = lambda: db.get_engine(cfg.database_url)
    api.app.dependency_overrides[api.get_config] = lambda: cfg
    try:
        r = TestClient(api.app).get(path, params=params)
        assert r.status_code == 200, r.text
        return r.content
    finally:
        api.app.dependency_overrides.clear()
        api.cache.clear()


def test_export_snapshot_matches_api(prepared, tmp_path, capsys):
    cfg = prepared
    bootstrap(cfg)
    out = tmp_path / "site" / "data"
    capsys.readouterr()
    assert cli.main(["export-snapshot", "--out", str(out), "--git-commit", "abc123"]) == 0
    res = json.loads(capsys.readouterr().out)
    assert not api.app.dependency_overrides          # overrides restored

    stores = [s["store_id"] for s in json.loads((out / "stores.json").read_bytes())]
    assert stores == ["CA_1", "TX_1"]
    expected = {"snapshot.json", "health.json", "stores.json", "metrics.json"}
    for s in stores:
        items = json.loads((out / "stores" / s / "items.json").read_bytes())["items"]
        assert items
        expected |= {f"stores/{s}/{f}.json" for f in ("items", "overview", "recommendations")}
        expected |= {f"stores/{s}/forecast/{it['item_id']}.json" for it in items}
    written = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert written == expected
    assert res["files"] == len(expected)
    # no temp/old trees left next to the output
    assert [p.name for p in out.parent.iterdir()] == ["data"]

    # byte-for-byte equal to the API
    item = json.loads((out / "stores/TX_1/items.json").read_bytes())["items"][-1]["item_id"]
    for rel, path, params in [
        ("health.json", "/health", None),
        ("stores.json", "/stores", None),
        ("metrics.json", "/metrics", None),
        ("stores/CA_1/items.json", "/items", {"store": "CA_1"}),
        ("stores/CA_1/overview.json", "/overview", {"store": "CA_1"}),
        ("stores/TX_1/recommendations.json", "/recommendations", {"store": "TX_1"}),
        (f"stores/TX_1/forecast/{item}.json", "/forecast", {"store": "TX_1", "item": item}),
    ]:
        assert (out / rel).read_bytes() == _api_bytes(cfg, path, params), rel

    fc = json.loads((out / f"stores/TX_1/forecast/{item}.json").read_bytes())
    assert len(fc["forecast"]) == cfg.horizon and fc["history"]

    meta = json.loads((out / "snapshot.json").read_bytes())
    health = json.loads((out / "health.json").read_bytes())
    assert meta["mode"] == "snapshot" and meta["stores"] == stores
    assert meta["git_commit"] == "abc123"
    assert meta["model_version"] == health["model_version"] is not None
    assert meta["generated_at"].endswith("Z")
    assert meta["data_as_of"] == fc["history"][-1]["date"]

    # re-export one store into the same directory: replaced as a whole
    res2 = export_snapshot(cfg, out, stores=["CA_1"], git_commit="def456")
    assert res2["stores"] == {"CA_1": len(json.loads(
        (out / "stores/CA_1/items.json").read_bytes())["items"])}
    assert not (out / "stores" / "TX_1").exists()
    assert json.loads((out / "snapshot.json").read_bytes())["stores"] == ["CA_1"]
    assert [p.name for p in out.parent.iterdir()] == ["data"]

    with pytest.raises(SnapshotError, match="unknown store"):
        export_snapshot(cfg, out, stores=["XX_9"])
    assert (out / "stores/CA_1/items.json").exists()     # failed export keeps the old snapshot


def test_export_snapshot_errors(cfg, tmp_path):
    with pytest.raises(SnapshotError, match="bootstrap"):
        export_snapshot(cfg, tmp_path / "out")
    eng = db.get_engine(cfg.database_url)
    db.init_db(eng)
    db.replace_rows(eng, db.items, pd.DataFrame([
        {"store_id": "CA_1", "item_id": "../evil", "dept_id": "D", "cat_id": "C", "state_id": "CA"}]))
    with pytest.raises(SnapshotError, match="file name"):
        export_snapshot(cfg, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not any(p.name.startswith(".out.tmp-") for p in tmp_path.iterdir())
    assert not api.app.dependency_overrides
