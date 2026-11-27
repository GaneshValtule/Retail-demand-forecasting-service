"""Download the M5 competition files from Kaggle.

Needs Kaggle API credentials and the competition rules accepted once on the
website (https://www.kaggle.com/competitions/m5-forecasting-accuracy/rules).
"""
from __future__ import annotations

import logging
import os
import zipfile
from pathlib import Path

from ..config import Config
from .store import CALENDAR_FILE, PRICES_FILE, SALES_FILE

log = logging.getLogger(__name__)

COMPETITION = "m5-forecasting-accuracy"
FILES = (SALES_FILE, PRICES_FILE, CALENDAR_FILE)
RULES_URL = f"https://www.kaggle.com/competitions/{COMPETITION}/rules"

CREDENTIALS_HELP = (
    "Kaggle API credentials not found. Create a token at https://www.kaggle.com/settings/api, then either\n"
    "  * save kaggle.json to ~/.kaggle/kaggle.json (chmod 600), or\n"
    "  * set KAGGLE_USERNAME and KAGGLE_KEY (or KAGGLE_API_TOKEN) in the environment.\n"
    "In Docker, pass the variables with -e or mount ~/.kaggle into the container.\n"
    f"You must also accept the competition rules once at {RULES_URL}\n"
    "Without Kaggle access, run `synth` to generate a synthetic dataset instead."
)


class DownloadError(RuntimeError):
    """The M5 files could not be fetched from Kaggle."""


class KaggleCredentialsError(DownloadError):
    """No (valid) Kaggle API credentials."""


class KaggleRulesError(DownloadError):
    """Authenticated, but the competition rules have not been accepted."""


def _config_dirs() -> list[Path]:
    home = Path.home()
    dirs = []
    if os.environ.get("KAGGLE_CONFIG_DIR"):
        dirs.append(Path(os.environ["KAGGLE_CONFIG_DIR"]))
    dirs.append(home / ".kaggle")
    dirs.append(Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "kaggle")
    return dirs


def credentials_source() -> str | None:
    """Where Kaggle credentials would be read from, or None if there are none."""
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return "KAGGLE_USERNAME/KAGGLE_KEY"
    if os.environ.get("KAGGLE_API_TOKEN"):
        return "KAGGLE_API_TOKEN"
    for d in _config_dirs():
        for name in ("kaggle.json", "access_token", "access_token.txt", "credentials.json"):
            if (d / name).is_file():
                return str(d / name)
    return None


def _status_code(exc: BaseException) -> int | None:
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None) or getattr(exc, "status", None)
    return int(code) if isinstance(code, int) else None


def _translate(exc: Exception, file_name: str) -> DownloadError:
    code = _status_code(exc)
    text = str(exc)
    if code == 403 or (code is None and ("403" in text or "Forbidden" in text)):
        return KaggleRulesError(
            f"Kaggle refused access to {COMPETITION} (HTTP 403). Accept the competition rules at "
            f"{RULES_URL} with the account that owns the API token, then retry.")
    if code == 401 or (code is None and ("401" in text or "Unauthorized" in text)):
        return KaggleCredentialsError(f"Kaggle rejected the API credentials (HTTP 401).\n{CREDENTIALS_HELP}")
    return DownloadError(f"downloading {file_name} from {COMPETITION} failed: {exc}")


def _api():
    """Authenticated ``KaggleApi``; raises :class:`KaggleCredentialsError` instead of exiting."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
    except ImportError as exc:  # pragma: no cover - kaggle is in requirements
        raise DownloadError("the `kaggle` package is not installed (pip install kaggle)") from exc
    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit as exc:  # the kaggle client calls exit(1) when it finds no credentials
        raise KaggleCredentialsError(CREDENTIALS_HELP) from exc
    except Exception as exc:
        raise _translate(exc, "credentials") from exc
    return api


def _unzip(out: Path, file_name: str) -> None:
    """Extract ``file_name`` if the server delivered it as ``file_name.zip``."""
    archive = out / f"{file_name}.zip"
    if not archive.exists():
        return
    with zipfile.ZipFile(archive) as zf:
        member = next((m for m in zf.namelist() if Path(m).name == file_name), None)
        if member is None:
            raise DownloadError(f"{archive} does not contain {file_name}")
        tmp = out / f"{file_name}.part"
        with zf.open(member) as src, open(tmp, "wb") as dst:
            while chunk := src.read(1 << 20):
                dst.write(chunk)
        tmp.replace(out / file_name)
    archive.unlink()


def download_m5(cfg: Config, force: bool = False) -> Path:
    """Fetch sales_train_evaluation.csv, sell_prices.csv and calendar.csv into ``cfg.paths.m5_dir``.

    Files already present are kept unless ``force``. Returns the directory.
    """
    out = cfg.paths.m5_dir
    todo = [f for f in FILES if force or not (out / f).exists()]
    if not todo:
        log.info("M5 files already present in %s", out)
        return out
    if credentials_source() is None:
        raise KaggleCredentialsError(CREDENTIALS_HELP)

    api = _api()
    out.mkdir(parents=True, exist_ok=True)
    for f in todo:
        log.info("downloading %s/%s -> %s", COMPETITION, f, out)
        try:
            api.competition_download_file(COMPETITION, f, path=str(out), force=True, quiet=True,
                                          unzip=True)
        except Exception as exc:
            raise _translate(exc, f) from exc
        _unzip(out, f)  # older clients leave the zip in place
        if not (out / f).exists():
            raise DownloadError(f"download of {f} finished but {out / f} is missing")
    return out


# Alias used by `cli.py download`.
download = download_m5
