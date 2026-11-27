"""Optional S3 mirroring of raw files and model artifacts.

Local disk is the working copy. When ``S3_BUCKET`` is set, files are also
uploaded so raw data and models survive the instance.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .config import Config

log = logging.getLogger(__name__)


def mirror(cfg: Config, path: Path, key: str) -> None:
    if not cfg.s3_bucket:
        return
    import boto3  # imported lazily: not needed locally or in tests

    s3 = boto3.client("s3")
    prefix = cfg["storage"]["s3_prefix"].strip("/")
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    for f in files:
        rel = key if path.is_file() else f"{key.rstrip('/')}/{f.relative_to(path).as_posix()}"
        try:
            s3.upload_file(str(f), cfg.s3_bucket, f"{prefix}/{rel}")
        except Exception:  # never fail the pipeline because a backup upload failed
            log.exception("S3 upload failed for %s", f)
