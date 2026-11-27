"""Async load test of ``GET /forecast``.

Picks random (store, item) pairs from ``/stores`` + ``/items`` and keeps
``--concurrency`` workers busy for ``--duration`` seconds. Prints request
count, error rate, throughput and p50/p95/p99 latency, and writes the result
to ``data/reports/loadtest.json``.

Inside the stack (no local Python needed):
    docker compose exec api python scripts/loadtest.py --base-url http://localhost:8000
Through nginx, as a browser would hit it:
    python scripts/loadtest.py --base-url http://localhost:8080/api
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "reports" / "loadtest.json"


def percentile(sorted_values: list[float], q: float) -> float | None:
    """Linear-interpolated percentile (q in [0, 100]) of an already sorted list."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


async def discover_targets(client: httpx.AsyncClient, stores: list[str] | None,
                           max_items: int) -> list[tuple[str, str]]:
    if not stores:
        r = await client.get("/stores")
        r.raise_for_status()
        stores = [s["store_id"] for s in r.json()]
    targets: list[tuple[str, str]] = []
    for store in stores:
        r = await client.get("/items", params={"store": store})
        r.raise_for_status()
        items = [it["item_id"] for it in r.json().get("items", [])]
        if max_items > 0:
            items = items[:max_items]
        targets += [(store, item) for item in items]
    return targets


async def worker(client: httpx.AsyncClient, targets: list[tuple[str, str]], rng: random.Random,
                 stop_at: float, record_from: float, latencies: list[float],
                 statuses: Counter, errors: Counter) -> None:
    while True:
        start = time.perf_counter()
        if start >= stop_at:
            return
        store, item = rng.choice(targets)
        status: int | str
        try:
            r = await client.get("/forecast", params={"store": store, "item": item})
            await r.aread()
            status = r.status_code
        except httpx.HTTPError as exc:
            status = type(exc).__name__
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        if start < record_from:  # warm-up: not recorded
            continue
        latencies.append(elapsed_ms)
        statuses[str(status)] += 1
        if status != 200:
            errors[str(status)] += 1


async def run(args: argparse.Namespace) -> dict:
    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    timeout = httpx.Timeout(args.timeout)
    async with httpx.AsyncClient(base_url=args.base_url.rstrip("/"), limits=limits,
                                 timeout=timeout) as client:
        stores = [s for s in (args.stores or "").split(",") if s] or None
        targets = await discover_targets(client, stores, args.max_items)
        if not targets:
            raise SystemExit("no items found: is the stack bootstrapped? (GET /items returned none)")
        rng = random.Random(args.seed)
        latencies: list[float] = []
        statuses: Counter = Counter()
        errors: Counter = Counter()
        t0 = time.perf_counter()
        record_from = t0 + args.warmup
        stop_at = record_from + args.duration
        await asyncio.gather(*[
            worker(client, targets, random.Random(rng.random()), stop_at, record_from,
                   latencies, statuses, errors)
            for _ in range(args.concurrency)
        ])
        wall = time.perf_counter() - record_from

    lat = sorted(latencies)
    n = len(lat)
    n_err = sum(errors.values())

    def rnd(x: float | None) -> float | None:
        return None if x is None else round(x, 2)

    return {
        "endpoint": "/forecast",
        "base_url": args.base_url,
        "started_at": started_at,
        "concurrency": args.concurrency,
        "duration_s": args.duration,
        "warmup_s": args.warmup,
        "n_targets": len(targets),
        "requests": n,
        "errors": n_err,
        "error_rate": round(n_err / n, 4) if n else None,
        "throughput_rps": round(n / wall, 1) if wall > 0 else None,
        "latency_ms": {
            "mean": rnd(sum(lat) / n) if n else None,
            "p50": rnd(percentile(lat, 50)),
            "p95": rnd(percentile(lat, 95)),
            "p99": rnd(percentile(lat, 99)),
            "max": rnd(lat[-1]) if n else None,
        },
        "status_counts": dict(statuses),
        "client": {"python": platform.python_version(), "httpx": httpx.__version__},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000", help="API root (default %(default)s)")
    p.add_argument("--concurrency", "-c", type=int, default=20, help="parallel workers (default %(default)s)")
    p.add_argument("--duration", "-d", type=float, default=30.0, help="measured seconds (default %(default)s)")
    p.add_argument("--warmup", type=float, default=2.0, help="unrecorded seconds first (default %(default)s)")
    p.add_argument("--timeout", type=float, default=10.0, help="per-request timeout seconds")
    p.add_argument("--stores", default="", help="comma-separated stores (default: all from /stores)")
    p.add_argument("--max-items", type=int, default=0, help="limit items per store (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="JSON report path (default %(default)s)")
    p.add_argument("--max-error-rate", type=float, default=None,
                   help="exit 1 if the error rate is above this fraction")
    args = p.parse_args(argv)

    result = asyncio.run(run(args))
    lat = result["latency_ms"]
    print(f"requests     {result['requests']}  ({result['throughput_rps']} req/s, "
          f"concurrency {args.concurrency}, {args.duration:.0f}s, {result['n_targets']} items)")
    print(f"errors       {result['errors']}  (error rate {result['error_rate']:.2%})"
          if result["error_rate"] is not None else "errors       n/a")
    print(f"latency ms   p50 {lat['p50']}  p95 {lat['p95']}  p99 {lat['p99']}  max {lat['max']}")
    if result["errors"]:
        print(f"statuses     {result['status_counts']}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out}")

    if args.max_error_rate is not None and (result["error_rate"] or 0) > args.max_error_rate:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
