"""Static snapshot of the API: every GET the dashboard makes, written as JSON files.

``export_snapshot(cfg, out_dir)`` calls the real FastAPI app in-process (Starlette
``TestClient``) with the engine pointed at ``cfg.database_url``, so each file is
byte-for-byte the body the live API returns for that request and the shapes cannot
drift from the API. Layout (see docs/CONTRACTS.md, "Static snapshot"):

    <out>/snapshot.json                       {mode, generated_at, data_as_of, model_version, stores, git_commit}
    <out>/health.json | stores.json | metrics.json
    <out>/stores/{store}/items.json | overview.json | recommendations.json
    <out>/stores/{store}/forecast/{item_id}.json

The tree is built in a temporary sibling directory and swapped in at the end, so a
reader (or an ``aws s3 sync``) never sees a half-written snapshot.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

from sqlalchemy import func, select

from . import db
from .config import Config

log = logging.getLogger(__name__)

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.~-]*$")   # store / item ids used as file names


class SnapshotError(RuntimeError):
    pass


def _safe(name: str, what: str) -> str:
    """File name for an id: ``encodeURIComponent`` semantics, like the dashboard's fetch URLs.

    Only ids that encoding leaves unchanged are accepted (all M5 ids are): a percent-encoded
    S3 key would be decoded on the way in by CloudFront/S3 and never match the request.
    """
    encoded = quote(name, safe="~")          # == encodeURIComponent for these characters
    if encoded != name or not SAFE_NAME.match(name):
        raise SnapshotError(f"{what} {name!r} cannot be used as a file name")
    return encoded


def _write(path: Path, body: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return len(body)


def _swap_into_place(tmp: Path, out: Path) -> None:
    """Replace ``out`` with ``tmp`` (rename, then delete the previous tree)."""
    old = None
    if out.exists():
        old = out.with_name(f".{out.name}.old-{int(time.time() * 1000)}")
        out.rename(old)
    try:
        tmp.rename(out)
    except OSError:
        if old is not None:          # put the previous snapshot back
            old.rename(out)
        raise
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _data_as_of(cfg: Config, stores: list[str]) -> str | None:
    eng = db.get_engine(cfg.database_url)
    sa = db.store_actuals
    with eng.connect() as conn:
        last = conn.execute(select(func.max(sa.c.date)).where(sa.c.store_id.in_(stores))).scalar()
    if last is None:
        return None
    return str(last)[:10]


def export_snapshot(cfg: Config, out_dir: str | Path, stores: list[str] | None = None,
                    git_commit: str | None = None) -> dict:
    """Write the static snapshot for ``stores`` (default: every store in ``/stores``)."""
    from fastapi.testclient import TestClient

    from .api import main as api

    t0 = time.time()
    out = Path(out_dir).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    engine = db.get_engine(cfg.database_url)
    if not db.has_schema(engine):
        raise SnapshotError(f"no forecast tables in {engine.url.render_as_string(hide_password=True)}"
                            " - run bootstrap first")

    saved = dict(api.app.dependency_overrides)
    api.app.dependency_overrides[api.get_engine_dep] = lambda: engine
    api.app.dependency_overrides[api.get_config] = lambda: cfg
    api.cache.clear()                        # never export a cached (older) response
    tmp = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    n_files = n_bytes = 0
    try:
        with TestClient(api.app, raise_server_exceptions=True) as client:
            def get(path: str, params: dict | None = None) -> bytes:
                r = client.get(path, params=params)
                if r.status_code != 200:
                    raise SnapshotError(f"GET {path} {params or ''} -> {r.status_code}: {r.text[:200]}")
                return r.content

            def put(rel: str, body: bytes) -> None:
                nonlocal n_files, n_bytes
                n_bytes += _write(tmp / rel, body)
                n_files += 1

            health = get("/health")
            put("health.json", health)
            stores_body = get("/stores")
            put("stores.json", stores_body)
            put("metrics.json", get("/metrics"))

            known = [s["store_id"] for s in json.loads(stores_body)]
            if stores:
                missing = sorted(set(stores) - set(known))
                if missing:
                    raise SnapshotError(f"unknown store(s) {missing}; the database has {known}")
                chosen = [s for s in known if s in set(stores)]
            else:
                chosen = known

            per_store: dict[str, int] = {}
            for store in chosen:
                base = f"stores/{_safe(store, 'store id')}"
                q = {"store": store}
                items_body = get("/items", q)
                put(f"{base}/items.json", items_body)
                put(f"{base}/overview.json", get("/overview", q))
                put(f"{base}/recommendations.json", get("/recommendations", q))
                item_ids = [it["item_id"] for it in json.loads(items_body)["items"]]
                for item in item_ids:
                    put(f"{base}/forecast/{_safe(item, 'item id')}.json",
                        get("/forecast", {"store": store, "item": item}))
                per_store[store] = len(item_ids)
                log.info("snapshot: %s: %d forecast files", store, len(item_ids))

        if git_commit is None:
            from .models.tracking import git_commit as _git_commit
            git_commit = _git_commit()
        meta = {
            "mode": "snapshot",
            "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
                              .isoformat().replace("+00:00", "Z"),
            "data_as_of": _data_as_of(cfg, chosen) if chosen else None,
            "model_version": json.loads(health).get("model_version"),
            "stores": chosen,
            "git_commit": git_commit,
        }
        put("snapshot.json", json.dumps(meta, separators=(",", ":")).encode())
        _swap_into_place(tmp, out)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    finally:
        api.app.dependency_overrides.clear()
        api.app.dependency_overrides.update(saved)
        api.cache.clear()

    return {"out": str(out), "stores": per_store, "files": n_files,
            "mb": round(n_bytes / 1e6, 2), "seconds": round(time.time() - t0, 1),
            "snapshot": meta}
