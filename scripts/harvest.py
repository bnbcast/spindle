"""Harvest archive.org text documents in resumable batches.

Usage:
    python scripts/harvest.py --batches 4 --batch-size 150 --start-offset 25

Each batch discovers entries by offset, writes
data/manifests/harvest-<offset>.jsonl, then collects them. Safe to re-run:
the store dedupes by sha256 and already-collected documents are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from spindle import config
from spindle.collect import collect
from spindle.sources import discover
from spindle.util import write_jsonl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", default="nasa_techdocs")
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=150)
    parser.add_argument("--start-offset", type=int, default=0)
    parser.add_argument("--timeout", type=int, default=20)
    args = parser.parse_args()

    config.ensure_dirs()
    offset = args.start_offset
    for batch in range(args.batches):
        manifest = config.MANIFESTS / f"harvest-{offset:06d}.jsonl"
        try:
            entries = discover(
                "archive",
                [""],
                args.batch_size,
                collection=args.collection,
                text_only=True,
                offset=offset,
            )
            write_jsonl(manifest, entries)
            print(f"batch {batch}: discovered {len(entries)} entries at offset {offset}")
            if entries:
                collect(manifest, timeout=args.timeout, delay=0.1)
        except Exception as exc:  # keep harvesting the other batches
            print(f"batch {batch} at offset {offset} failed: {exc}")
        offset += args.batch_size


if __name__ == "__main__":
    main()
