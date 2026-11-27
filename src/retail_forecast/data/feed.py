"""Simulated live feed: release held-back days one at a time, then ingest them."""
from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass

import pandas as pd

from ..config import Config
from ..storage import mirror
from .dataset import daily_price_matrix
from .store import append_day, load_state, load_static, save_state
from .validate import ValidationResult, validate_day

log = logging.getLogger(__name__)


def release_next_day(cfg: Config) -> int | None:
    """Move the next held-back day into the inbox. Returns its day number."""
    state = load_state(cfg)
    d = state["last_released"] + 1
    src = cfg.paths.holdout / f"d_{d:04d}.csv"
    if not src.exists():
        log.info("feed exhausted: no day d_%d left to release", d)
        return None
    shutil.move(str(src), cfg.paths.feed_inbox / src.name)
    state["last_released"] = d
    save_state(cfg, state)
    log.info("released d_%d", d)
    return d


@dataclass
class IngestOutcome:
    file: str
    d: int | None
    ok: bool
    errors: list[str]
    warnings: list[str]


def ingest_inbox(cfg: Config) -> list[IngestOutcome]:
    """Validate and append every file in the inbox, oldest first.

    Valid days are appended to processed storage and copied to ``raw/``;
    invalid ones go to ``feed/rejected/`` and are never trained on.
    """
    meta, cal, prices = load_static(cfg)
    price_matrix = daily_price_matrix(meta, prices, cal)
    outcomes = []
    for f in sorted(cfg.paths.feed_inbox.glob("*.csv")):
        state = load_state(cfg)
        expected = state["last_ingested"] + 1
        feed: pd.DataFrame | None = None
        try:
            feed = pd.read_csv(f, dtype={"id": str})
            res = validate_day(feed, expected_day=expected, meta=meta, calendar=cal,
                               price_matrix=price_matrix)
        except Exception as exc:  # unreadable / malformed file
            res = ValidationResult(False, [f"unreadable: {type(exc).__name__}: {exc}"])
        d = _day_in_file(feed)
        if res.ok:
            append_day(cfg, feed)
            dest = cfg.paths.raw / f.name
            shutil.move(str(f), dest)
            mirror(cfg, dest, f"raw/{f.name}")
            state["last_ingested"] = d
            save_state(cfg, state)
            log.info("ingested %s", f.name)
        else:
            dest = cfg.paths.rejected / f.name
            shutil.move(str(f), dest)
            mirror(cfg, dest, f"rejected/{f.name}")
            log.warning("rejected %s: %s", f.name, "; ".join(res.errors))
        outcomes.append(IngestOutcome(f.name, d, res.ok, res.errors, res.warnings))
    return outcomes


def _day_in_file(feed: pd.DataFrame | None) -> int | None:
    """Best-effort day number of a (possibly malformed) feed file, for logging."""
    if feed is None or "d" not in feed.columns or feed.empty:
        return None
    d = pd.to_numeric(feed["d"], errors="coerce").dropna().unique()
    return int(d[0]) if len(d) == 1 and float(d[0]).is_integer() else None
