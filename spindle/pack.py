"""Pack documents into compact, compressed shards.

Layout:

    data/processed/packed/shard-00000.jsonl.gz
    data/processed/packed/index.jsonl
    data/processed/packed/stats.json

Each shard line is a compact document record (short keys, arrays instead of
objects, empty fields dropped):

    {"v":1,"id":"6ea8ab95a16b","sha":"6ea8...","src":"fixtures","lic":"internal",
     "t":"datasheet_a.txt","sp":"train",
     "s":[["specifications",1,1,"Input voltage: 24 VDC ..."]]}

Shards are gzip members with mtime=0, so output is byte-reproducible.
Packing the deduplicated corpus is typically 3-6x smaller than the parsed
JSON on disk and 100x+ smaller than the raw PDFs.
"""

from __future__ import annotations

import gzip
import io
import json
from pathlib import Path

from . import config
from .extract import extract_sections
from .store import Store
from .util import JsonlWriter, read_json_any, read_jsonl, write_json, write_jsonl

SHARD_DOCS = 5000


class _Shard:
    """Streaming gzip shard with a fixed mtime (reproducible bytes)."""

    def __init__(self, path: Path, compresslevel: int = 6):
        self.path = path
        self._raw = path.open("wb")
        self._gzip = gzip.GzipFile(
            filename="", mode="wb", fileobj=self._raw, compresslevel=compresslevel, mtime=0
        )
        self._text = io.TextIOWrapper(self._gzip, encoding="utf-8", newline="\n")

    def write(self, text: str) -> None:
        self._text.write(text)

    def close(self) -> None:
        self._text.close()  # flushes and closes the gzip layer
        self._raw.close()


def compact_record(parsed: dict, sections: list[dict], split: str = "") -> dict:
    sha = parsed.get("sha256", "")
    record: dict = {"v": 1, "id": sha[:16], "sha": sha}
    for key, value in (
        ("src", parsed.get("source")),
        ("lic", parsed.get("license")),
        ("t", parsed.get("title")),
        ("sp", split),
    ):
        if value:
            record[key] = value
    record["s"] = [
        [section["section"], section["page_start"], section["page_end"], section["text"]]
        for section in sections
    ]
    return record


def _document_entries(store: Store) -> list[tuple[str, str]]:
    corpus_path = config.PROCESSED / "corpus.jsonl"
    if corpus_path.exists():
        rows = [(row["sha256"], row.get("split", "")) for row in read_jsonl(corpus_path)]
        if rows:
            return rows
    return [(sha, "") for sha in sorted(store.ledger)]


def pack(
    *,
    limit: int | None = None,
    shard_docs: int = SHARD_DOCS,
    store: Store | None = None,
) -> dict:
    store = store or Store()
    out_dir = config.PROCESSED / "packed"
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "docs": 0,
        "shards": 0,
        "skipped": 0,
        "text_bytes": 0,
        "parsed_bytes": 0,
        "packed_bytes": 0,
    }

    entries = _document_entries(store)
    if limit is not None:
        entries = entries[:limit]

    index_rows: list[dict] = []
    shard: _Shard | None = None
    shard_name = ""
    docs_in_shard = 0
    try:
        for sha, split in entries:
            parsed_path = config.parsed_path(sha)
            parsed = read_json_any(parsed_path)
            if not parsed:
                stats["skipped"] += 1
                continue

            sections = extract_sections(parsed.get("pages", []), doc=sha)
            if not sections:
                sections = [
                    {
                        "section": "body",
                        "page_start": 1,
                        "page_end": len(parsed.get("pages", [])) or 1,
                        "text": parsed.get("text", ""),
                    }
                ]
            record = compact_record(parsed, sections, split)
            payload = json.dumps(
                record, ensure_ascii=False, separators=(",", ":"), sort_keys=True
            )

            if shard is None or docs_in_shard >= shard_docs:
                if shard is not None:
                    shard.close()
                shard_name = f"shard-{stats['shards']:05d}.jsonl.gz"
                shard = _Shard(out_dir / shard_name)
                stats["shards"] += 1
                docs_in_shard = 0

            shard.write(payload + "\n")
            docs_in_shard += 1
            stats["docs"] += 1
            stats["text_bytes"] += len(parsed.get("text", "").encode("utf-8"))
            stats["parsed_bytes"] += parsed_path.stat().st_size
            index_rows.append({"id": record["id"], "sha": sha, "shard": shard_name})
    finally:
        if shard is not None:
            shard.close()

    for path in sorted(out_dir.glob("shard-*.jsonl.gz")):
        stats["packed_bytes"] += path.stat().st_size
    if stats["packed_bytes"]:
        stats["text_ratio"] = round(stats["text_bytes"] / stats["packed_bytes"], 2)
        stats["parsed_ratio"] = round(stats["parsed_bytes"] / stats["packed_bytes"], 2)
    else:
        stats["text_ratio"] = stats["parsed_ratio"] = 0.0

    write_jsonl(out_dir / "index.jsonl", index_rows)
    write_json(out_dir / "stats.json", stats)
    print(
        f"pack: {stats['docs']} docs in {stats['shards']} shards, "
        f"{stats['text_bytes']} -> {stats['packed_bytes']} bytes "
        f"({stats['text_ratio']}x text, {stats['parsed_ratio']}x parsed)"
    )
    return stats
