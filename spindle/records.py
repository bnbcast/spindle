"""Record constructors - the single place where artifact shapes live.

See docs/SCHEMA.md for the documented formats.
"""

from __future__ import annotations

from .util import estimate_tokens, now_iso


def ledger_entry(
    *,
    sha256: str,
    origin: str,
    license: str,
    source: str,
    title: str,
    kind: str,
    size: int,
    tags: tuple[str, ...] | list[str] = (),
    retrieved_at: str | None = None,
) -> dict:
    return {
        "sha256": sha256,
        "origin": origin,
        "license": license,
        "source": source,
        "title": title,
        "kind": kind,
        "bytes": size,
        "tags": list(tags),
        "retrieved_at": retrieved_at or now_iso(),
    }


def corpus_record(
    *,
    sha256: str,
    entry: dict,
    parsed: dict,
    cluster: str,
    split: str,
    quality: dict,
) -> dict:
    text = parsed.get("text", "")
    return {
        "id": sha256[:16],
        "sha256": sha256,
        "source": entry.get("source", ""),
        "license": entry.get("license", ""),
        "title": entry.get("title", ""),
        "kind": entry.get("kind", ""),
        "pages": len(parsed.get("pages", [])),
        "chars": len(text),
        "tokens_est": estimate_tokens(text),
        "cluster": cluster,
        "split": split,
        "quality": quality,
    }


def spec_record(
    *,
    doc: str,
    page: int,
    field: str,
    value: float,
    value_high: float | None,
    unit: str,
    raw: str,
    context: str,
    confidence: float,
) -> dict:
    return {
        "doc": doc,
        "page": page,
        "field": field,
        "value": value,
        "value_high": value_high,
        "unit": unit,
        "raw": raw,
        "context": context,
        "confidence": round(confidence, 2),
    }


def card_record(
    *,
    doc: str,
    section: str,
    page_start: int,
    page_end: int,
    text: str,
) -> dict:
    return {
        "doc": doc,
        "section": section,
        "page_start": page_start,
        "page_end": page_end,
        "text": text,
        "chars": len(text),
    }
