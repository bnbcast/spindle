"""Build the deduplicated corpus and cluster-disjoint splits."""

from __future__ import annotations

from . import config
from .dedupe import plan_duplicates
from .normalize import quality, quality_issues
from .records import corpus_record
from .store import Store
from .util import now_iso, read_json_any, write_json, write_jsonl


def _split_for(cluster: str, *, val_pct: int = 1, test_pct: int = 1) -> str:
    bucket = int(cluster[:8], 16) % 100
    if bucket < 100 - val_pct - test_pct:
        return "train"
    return "val" if bucket < 100 - test_pct else "test"


def build(
    *,
    min_chars: int = 500,
    val_pct: int = 1,
    test_pct: int = 1,
    store: Store | None = None,
) -> dict:
    store = store or Store()
    docs = []
    rejected: dict[str, str] = {}

    for sha, entry in sorted(store.ledger.items()):
        parsed = read_json_any(config.parsed_path(sha))
        if not parsed:
            rejected[sha] = "not_parsed"
            continue
        text = parsed.get("text", "")
        issues = quality_issues(text, min_chars=min_chars)
        if issues:
            rejected[sha] = ",".join(issues)
            continue
        docs.append({"sha256": sha, "text": text, "parsed": parsed, "entry": entry})

    duplicate_plan = plan_duplicates(docs)
    duplicate_rows = {row["sha256"]: row for row in duplicate_plan}

    corpus = []
    for doc in docs:
        row = duplicate_rows[doc["sha256"]]
        if not row["keep"]:
            continue
        parsed = doc["parsed"]
        corpus.append(
            corpus_record(
                sha256=doc["sha256"],
                entry=doc["entry"],
                parsed=parsed,
                cluster=row["cluster"],
                split=_split_for(row["cluster"], val_pct=val_pct, test_pct=test_pct),
                quality=quality(parsed.get("text", "")),
            )
        )

    write_jsonl(config.PROCESSED / "corpus.jsonl", corpus)
    write_jsonl(config.PROCESSED / "dupes.jsonl", duplicate_plan)
    for split in ("train", "val", "test"):
        write_jsonl(
            config.PROCESSED / f"corpus.{split}.jsonl",
            (row for row in corpus if row["split"] == split),
        )

    def count(key: str) -> dict:
        counts: dict[str, int] = {}
        for row in corpus:
            counts[row[key]] = counts.get(row[key], 0) + 1
        return dict(sorted(counts.items()))

    reason_counts: dict[str, int] = {}
    for reason in rejected.values():
        for part in reason.split(","):
            reason_counts[part] = reason_counts.get(part, 0) + 1

    stats = {
        "generated_at": now_iso(),
        "docs_in_store": len(store.ledger),
        "docs_considered": len(docs),
        "docs_rejected": len(rejected),
        "reject_reasons": dict(sorted(reason_counts.items())),
        "docs_kept": len(corpus),
        "duplicate_clusters": len({row["cluster"] for row in duplicate_plan}),
        "pages": sum(row["pages"] for row in corpus),
        "chars": sum(row["chars"] for row in corpus),
        "tokens_est": sum(row["tokens_est"] for row in corpus),
        "by_license": count("license"),
        "by_source": count("source"),
        "by_split": count("split"),
    }
    write_json(config.PROCESSED / "stats.json", stats)
    print(
        f"build: {len(corpus)} docs kept, {len(rejected)} rejected, "
        f"~{stats['tokens_est']} tokens"
    )
    return stats
