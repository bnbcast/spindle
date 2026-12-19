"""Runtime configuration and data directory layout."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def data_root() -> Path:
    return Path(os.environ.get("SPINDLE_DATA_DIR", str(ROOT / "data")))


DATA = data_root()
INBOX = DATA / "inbox"
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
PARSED = DATA / "parsed"
PROCESSED = DATA / "processed"
QUARANTINE = DATA / "quarantine"
EVALS = DATA / "evals"
LEDGER = DATA / "ledger.jsonl"

DIRS = (INBOX, RAW, MANIFESTS, PARSED, PROCESSED, QUARANTINE, EVALS)


def ensure_dirs() -> None:
    for path in DIRS:
        path.mkdir(parents=True, exist_ok=True)


def parsed_path(sha: str) -> Path:
    """Existing parsed artifact for a document (gzip preferred over legacy JSON)."""
    gz = PARSED / f"{sha}.json.gz"
    return gz if gz.exists() else PARSED / f"{sha}.json"


def new_parsed_path(sha: str) -> Path:
    return PARSED / f"{sha}.json.gz"
