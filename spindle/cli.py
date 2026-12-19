"""Command-line interface: python -m spindle <command>."""

from __future__ import annotations

import argparse

from . import __version__, config
from .build import build
from .collect import collect
from .extract import extract_all
from .parse import parse_all
from .report import report
from .store import Store


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spindle", description="Manufacturing corpus and extraction pipeline"
    )
    parser.add_argument("--version", action="version", version=f"spindle {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("collect", help="fetch documents listed in a manifest")
    p.add_argument("--manifest", required=True, help="JSONL manifest path")
    p.add_argument("--limit", type=int)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--delay", type=float, default=0.5, help="seconds between remote fetches")
    p.add_argument("--ignore-robots", action="store_true")

    sub.add_parser("inbox", help="ingest files dropped in data/inbox")

    p = sub.add_parser("parse", help="parse stored documents into text")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true", help="re-parse cached documents")

    p = sub.add_parser("extract", help="extract specs and section cards")
    p.add_argument("--limit", type=int)

    p = sub.add_parser("build", help="build the deduplicated corpus and splits")
    p.add_argument("--min-chars", type=int, default=500)

    p = sub.add_parser("report", help="print corpus stats")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("pipeline", help="collect -> parse -> extract -> build -> report")
    p.add_argument("--manifest", help="optional manifest to collect first")
    p.add_argument("--limit", type=int)
    p.add_argument("--min-chars", type=int, default=500)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    config.ensure_dirs()

    if args.command == "collect":
        collect(
            args.manifest,
            limit=args.limit,
            dry_run=args.dry_run,
            delay=args.delay,
            ignore_robots=args.ignore_robots,
        )
    elif args.command == "inbox":
        stats = Store().ingest_inbox()
        print(f"inbox: {stats['collected']} new, {stats['skipped']} existing")
    elif args.command == "parse":
        parse_all(limit=args.limit, force=args.force)
    elif args.command == "extract":
        extract_all(limit=args.limit)
    elif args.command == "build":
        build(min_chars=args.min_chars)
    elif args.command == "report":
        report(as_json=args.json)
    elif args.command == "pipeline":
        if args.manifest:
            collect(args.manifest, limit=args.limit)
        parse_all(limit=args.limit)
        extract_all(limit=args.limit)
        build(min_chars=args.min_chars)
        report()
    else:  # pragma: no cover - argparse enforces the choices
        parser.error(f"unknown command: {args.command}")
    return 0
