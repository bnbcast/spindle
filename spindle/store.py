"""Content-addressed raw store plus the provenance ledger."""

from __future__ import annotations

from pathlib import Path

from . import config
from .records import ledger_entry
from .util import append_jsonl, read_jsonl, sha256_bytes

EXT_BY_KIND = {
    "pdf": ".pdf",
    "text": ".txt",
    "html": ".html",
    "json": ".json",
    "bin": ".bin",
}

_KIND_BY_SUFFIX = {
    ".pdf": "pdf",
    ".txt": "text",
    ".md": "text",
    ".csv": "text",
    ".tsv": "text",
    ".log": "text",
    ".html": "html",
    ".htm": "html",
    ".json": "json",
    ".jsonl": "text",
}


def guess_kind(name: str) -> str:
    return _KIND_BY_SUFFIX.get(Path(name).suffix.lower(), "bin")


def kind_for(requested: str, *, ctype: str | None = None, name: str = "") -> str:
    if requested and requested != "auto":
        return requested
    if ctype:
        if ctype == "application/pdf":
            return "pdf"
        if ctype == "text/html":
            return "html"
        if ctype in ("text/plain", "text/markdown", "text/csv"):
            return "text"
        if ctype == "application/json":
            return "json"
    return guess_kind(name)


class Store:
    """Raw documents keyed by sha256, with a JSONL provenance ledger."""

    def __init__(self, data_dir: Path | None = None):
        self.data_dir = Path(data_dir) if data_dir else config.DATA
        self.raw_dir = self.data_dir / "raw"
        self.inbox_dir = self.data_dir / "inbox"
        self.ledger_path = self.data_dir / "ledger.jsonl"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self._ledger: dict[str, dict] | None = None

    @property
    def ledger(self) -> dict[str, dict]:
        if self._ledger is None:
            self._ledger = {row["sha256"]: row for row in read_jsonl(self.ledger_path)}
        return self._ledger

    def path_for(self, sha: str, kind: str) -> Path:
        ext = EXT_BY_KIND.get(kind, ".bin")
        return self.raw_dir / sha[:2] / f"{sha}{ext}"

    def put_bytes(
        self,
        data: bytes,
        kind: str,
        *,
        origin: str,
        license: str,
        source: str,
        title: str = "",
        tags: tuple[str, ...] | list[str] = (),
    ) -> tuple[str, Path, bool]:
        """Store bytes, record provenance once, and report whether they already existed."""
        sha = sha256_bytes(data)
        path = self.path_for(sha, kind)
        existed = path.exists()
        if not existed:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if sha not in self.ledger:
            entry = ledger_entry(
                sha256=sha,
                origin=origin,
                license=license,
                source=source,
                title=title or origin,
                kind=kind,
                size=len(data),
                tags=tags,
            )
            append_jsonl(self.ledger_path, entry)
            self.ledger[sha] = entry
        return sha, path, existed

    def put_file(
        self,
        src: str | Path,
        *,
        kind: str | None = None,
        origin: str | None = None,
        license: str = "internal",
        source: str = "inbox",
        title: str = "",
        tags: tuple[str, ...] | list[str] = (),
    ) -> tuple[str, Path, bool]:
        path = Path(src)
        data = path.read_bytes()
        return self.put_bytes(
            data,
            kind or guess_kind(path.name),
            origin=origin or str(path),
            license=license,
            source=source,
            title=title or path.name,
            tags=tags,
        )

    def ingest_inbox(self) -> dict:
        """Ingest every file dropped in data/inbox (treated as internal data)."""
        stats = {"collected": 0, "skipped": 0}
        for path in sorted(p for p in self.inbox_dir.rglob("*") if p.is_file()):
            _, _, existed = self.put_file(path)
            stats["skipped" if existed else "collected"] += 1
        return stats
