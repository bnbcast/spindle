"""Print a summary of the processed corpus."""

from __future__ import annotations

import json

from . import config
from .util import read_json


def report(as_json: bool = False) -> dict:
    stats = read_json(config.PROCESSED / "stats.json")
    if not stats:
        print("no stats yet - run `python -m spindle build` first")
        return {}
    if as_json:
        print(json.dumps(stats, indent=2, sort_keys=True))
        return stats

    print(f"docs kept      {stats['docs_kept']:>10}")
    print(f"docs rejected  {stats['docs_rejected']:>10}")
    print(f"pages          {stats['pages']:>10}")
    print(f"chars          {stats['chars']:>10,}")
    print(f"tokens (est)   {stats['tokens_est']:>10,}")
    print(f"clusters       {stats['duplicate_clusters']:>10}")

    for title, key in (
        ("by license", "by_license"),
        ("by source", "by_source"),
        ("by split", "by_split"),
    ):
        rows = stats.get(key, {})
        if not rows:
            continue
        print(f"\n{title}")
        for name, count in rows.items():
            print(f"  {name:<24} {count:>8}")

    reasons = stats.get("reject_reasons", {})
    if reasons:
        print("\nreject reasons")
        for name, count in reasons.items():
            print(f"  {name:<24} {count:>8}")
    return stats
