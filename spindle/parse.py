"""Parse raw documents into page-mapped text."""

from __future__ import annotations

from html.parser import HTMLParser

from . import config
from .normalize import normalize_text
from .store import Store
from .util import append_jsonl, now_iso, write_json_gz


class ParseError(RuntimeError):
    pass


class _TextHTMLParser(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}
    _BLOCK = {"p", "br", "div", "li", "tr", "h1", "h2", "h3", "h4", "section"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self._SKIP:
            self._skip_depth += 1
        elif tag in self._BLOCK:
            self._chunks.append("\n")

    def handle_endtag(self, tag):
        if tag in self._SKIP and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data):
        if not self._skip_depth:
            self._chunks.append(data)

    def text(self) -> str:
        return "".join(self._chunks)


def _decode_text(data: bytes) -> str:
    for encoding in ("utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _parse_pdf(data: bytes) -> tuple[list[str], dict, str]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise ParseError("PDF parsing requires PyMuPDF: pip install '.[pdf]'") from exc
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        pages = [page.get_text("text") for page in doc]
        meta = dict(doc.metadata or {})
    finally:
        doc.close()
    return pages, meta, "pymupdf"


def parse_bytes(data: bytes, kind: str, name: str = "") -> dict:
    if kind == "pdf":
        pages, meta, parser = _parse_pdf(data)
    elif kind == "html":
        html_parser = _TextHTMLParser()
        html_parser.feed(_decode_text(data))
        pages, meta, parser = [html_parser.text()], {}, "html.parser"
    elif kind in ("text", "json"):
        pages, meta, parser = [_decode_text(data)], {}, "text"
    else:
        raise ParseError(f"unsupported kind: {kind!r}")

    cleaned = [normalize_text(page) for page in pages]
    page_records = [
        {"n": number, "text": text} for number, text in enumerate(cleaned, start=1) if text.strip()
    ]
    return {
        "kind": kind,
        "name": name,
        "parser": parser,
        "meta": meta,
        "pages": page_records,
        "text": "\n\n".join(page["text"] for page in page_records),
    }


def parse_all(
    *,
    limit: int | None = None,
    force: bool = False,
    prune_raw: bool = False,
    store: Store | None = None,
) -> dict:
    store = store or Store()
    stats = {"parsed": 0, "skipped": 0, "failed": 0, "pruned": 0}
    ledger = sorted(store.ledger.items())
    if limit is not None:
        ledger = ledger[:limit]
    for sha, entry in ledger:
        out = config.parsed_path(sha)
        if out.exists() and not force:
            stats["skipped"] += 1
            continue
        raw = store.path_for(sha, entry["kind"])
        if not raw.exists():
            stats["failed"] += 1
            append_jsonl(
                config.QUARANTINE / "parse-errors.jsonl",
                {"sha256": sha, "error": f"missing raw file: {raw}", "at": now_iso()},
            )
            continue
        try:
            record = parse_bytes(
                raw.read_bytes(), entry["kind"], name=entry.get("title") or raw.name
            )
            record.update(
                {
                    "sha256": sha,
                    "source": entry.get("source", ""),
                    "license": entry.get("license", ""),
                    "title": entry.get("title", ""),
                    "parsed_at": now_iso(),
                }
            )
            write_json_gz(config.new_parsed_path(sha), record)
            stats["parsed"] += 1
            if prune_raw:
                # Raw bytes are a cache; provenance stays in the ledger and the
                # parsed text is the durable artifact. Origin can be re-fetched.
                raw.unlink(missing_ok=True)
                stats["pruned"] += 1
        except Exception as exc:
            stats["failed"] += 1
            append_jsonl(
                config.QUARANTINE / "parse-errors.jsonl",
                {"sha256": sha, "error": str(exc), "at": now_iso()},
            )
            print(f"[fail] {sha[:12]}: {exc}")
    print(
        f"parse: {stats['parsed']} parsed, {stats['skipped']} cached, "
        f"{stats['failed']} failed, {stats['pruned']} raw pruned"
    )
    return stats
