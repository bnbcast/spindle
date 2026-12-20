"""Command-line interface: python -m spindle <command>."""

from __future__ import annotations

import argparse

from . import __version__, config
from .build import build
from .collect import collect
from .eval import generate_questions, score_predictions
from .extract import extract_all
from .pack import pack
from .parse import parse_all
from .report import report
from .sources import discover
from .spdl import format_all
from .store import Store
from .tune import build_eval, build_sft, build_sft_mc
from .util import write_jsonl


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spindle", description="Manufacturing corpus and extraction pipeline"
    )
    parser.add_argument("--version", action="version", version=f"spindle {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("discover", help="write a manifest from public APIs")
    p.add_argument("--source", choices=["ntrs", "osti", "archive"], required=True)
    p.add_argument("--query", action="append", default=[], help="search query (repeatable)")
    p.add_argument("--collection", default="nasa_techdocs", help="archive.org collection")
    p.add_argument("--limit", type=int, default=100, help="documents per query")
    p.add_argument("--offset", type=int, default=0, help="skip N items (archive paging)")
    p.add_argument("--out", required=True, help="manifest JSONL to write")
    p.add_argument("--text", action="store_true", help="archive: fetch extracted text, not PDF")

    p = sub.add_parser("collect", help="fetch documents listed in a manifest")
    p.add_argument("--manifest", required=True, help="JSONL manifest path")
    p.add_argument("--limit", type=int)
    p.add_argument("--offset", type=int, default=0, help="skip the first N manifest entries")
    p.add_argument("--timeout", type=int, default=30, help="per-request timeout in seconds")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--delay", type=float, default=0.5, help="seconds between remote fetches")
    p.add_argument("--ignore-robots", action="store_true")

    sub.add_parser("inbox", help="ingest files dropped in data/inbox")

    p = sub.add_parser("parse", help="parse stored documents into text")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true", help="re-parse cached documents")
    p.add_argument(
        "--prune-raw",
        action="store_true",
        help="delete raw source files after a successful parse (parsed JSON is kept)",
    )

    p = sub.add_parser("extract", help="extract specs and section cards")
    p.add_argument("--limit", type=int)

    p = sub.add_parser("build", help="build the deduplicated corpus and splits")
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--val-pct", type=int, default=1, help="percent of clusters held out for val")
    p.add_argument("--test-pct", type=int, default=1, help="percent of clusters held out for test")

    p = sub.add_parser("format", help="convert parsed documents to SPDL text")
    p.add_argument("--limit", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--combine", action="store_true", help="also write one corpus.spdl stream")

    p = sub.add_parser("pack", help="pack the corpus into compact gzip shards")
    p.add_argument("--limit", type=int)
    p.add_argument("--shard-docs", type=int, default=5000)

    p = sub.add_parser("make-eval", help="build the manufacturing eval from held-out docs")
    p.add_argument("--per-task", type=int, default=40)
    p.add_argument("--seed", type=int, default=13)

    p = sub.add_parser("make-sft", help="build SFT pairs from train-split docs")
    p.add_argument("--max-pairs", type=int, default=4000)
    p.add_argument("--seed", type=int, default=13)

    p = sub.add_parser("make-sft-mc", help="build SFT pairs in multiple-choice eval format")
    p.add_argument("--per-task", type=int, default=100)
    p.add_argument("--seed", type=int, default=13)

    p = sub.add_parser("report", help="print corpus stats")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("eval-gen", help="generate eval questions from the corpus")
    p.add_argument("--target", type=int, default=200)
    p.add_argument("--per-doc", type=int, default=5)
    p.add_argument("--out")

    p = sub.add_parser("eval-score", help="score predictions against the eval set")
    p.add_argument("--questions", default=str(config.EVALS / "questions.jsonl"))
    p.add_argument("--predictions", required=True)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("pipeline", help="collect -> parse -> extract -> build -> format -> pack")
    p.add_argument("--manifest", help="optional manifest to collect first")
    p.add_argument("--limit", type=int)
    p.add_argument("--min-chars", type=int, default=500)
    p.add_argument("--prune-raw", action="store_true", help="delete raw files after parsing")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    config.ensure_dirs()

    if args.command == "discover":
        entries = discover(
            args.source,
            args.query or [""],
            args.limit,
            collection=args.collection,
            text_only=args.text,
            offset=args.offset,
        )
        count = write_jsonl(args.out, entries)
        print(f"discover: {count} entries -> {args.out}")
    elif args.command == "collect":
        collect(
            args.manifest,
            limit=args.limit,
            offset=args.offset,
            timeout=args.timeout,
            dry_run=args.dry_run,
            delay=args.delay,
            ignore_robots=args.ignore_robots,
        )
    elif args.command == "inbox":
        stats = Store().ingest_inbox()
        print(f"inbox: {stats['collected']} new, {stats['skipped']} existing")
    elif args.command == "parse":
        parse_all(limit=args.limit, force=args.force, prune_raw=args.prune_raw)
    elif args.command == "extract":
        extract_all(limit=args.limit)
    elif args.command == "build":
        build(min_chars=args.min_chars, val_pct=args.val_pct, test_pct=args.test_pct)
    elif args.command == "format":
        format_all(limit=args.limit, force=args.force, combine=args.combine)
    elif args.command == "pack":
        pack(limit=args.limit, shard_docs=args.shard_docs)
    elif args.command == "make-eval":
        build_eval(per_task=args.per_task, seed=args.seed)
    elif args.command == "make-sft":
        build_sft(max_pairs=args.max_pairs, seed=args.seed)
    elif args.command == "make-sft-mc":
        build_sft_mc(per_task=args.per_task, seed=args.seed)
    elif args.command == "report":
        report(as_json=args.json)
    elif args.command == "eval-gen":
        generate_questions(target=args.target, per_doc=args.per_doc, out=args.out)
    elif args.command == "eval-score":
        score_predictions(
            questions_path=args.questions,
            predictions_path=args.predictions,
            as_json=args.json,
        )
    elif args.command == "pipeline":
        if args.manifest:
            collect(args.manifest, limit=args.limit)
        parse_all(limit=args.limit, prune_raw=args.prune_raw)
        extract_all(limit=args.limit)
        build(min_chars=args.min_chars)
        format_all(limit=args.limit)
        pack(limit=args.limit)
        report()
    else:  # pragma: no cover - argparse enforces the choices
        parser.error(f"unknown command: {args.command}")
    return 0
