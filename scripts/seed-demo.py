"""Write a demo manifest pointing at the test fixtures.

Usage:
    python scripts/seed-demo.py
    python -m spindle pipeline --manifest data/manifests/demo.jsonl
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
OUT = ROOT / "data" / "manifests" / "demo.jsonl"
NAMES = ("datasheet_a.txt", "datasheet_a2.txt", "datasheet_b.txt")


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    entries = [
        {
            "origin": str((FIXTURES / name).resolve()),
            "license": "internal",
            "source": "fixtures",
            "title": name,
        }
        for name in NAMES
    ]
    with OUT.open("w", encoding="utf-8", newline="\n") as fh:
        for entry in entries:
            fh.write(json.dumps(entry) + "\n")
    print(f"wrote {OUT} ({len(entries)} entries)")
    print("next: python -m spindle pipeline --manifest data/manifests/demo.jsonl")


if __name__ == "__main__":
    main()
