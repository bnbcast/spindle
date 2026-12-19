"""SPDL - Spindle Document Language.

A small, line-oriented, round-trippable text format for training-ready
documents: metadata header, section blocks, escaped body lines.

    #!spindle v1
    @id 6ea8ab95a16b
    @sha256 6ea8ab95...
    @title datasheet_a.txt
    @source fixtures
    @license internal
    @chars 700
    @sections 2
    $$ section=specifications pages=1-1
    Input voltage: 24 VDC
    $$ section=troubleshooting pages=2-2
    Error code E-204 indicates overvoltage.
    #!end

Escaping is lossless: body lines beginning with `#!`, `@`, `$$`, or a
backslash are prefixed with one backslash when written and unescaped when
read, so document text can never be mistaken for structure.
"""

from __future__ import annotations

import re
from pathlib import Path

from . import config
from .extract import extract_sections
from .store import Store
from .util import JsonlWriter, collapse_ws, read_json_any, write_json

FORMAT_NAME = "spindle/1"
HEADER = "#!spindle v1"
END = "#!end"

_META_RE = re.compile(r"^@(?P<key>[a-z0-9_]+)\s+(?P<value>.*)$")
_SECTION_RE = re.compile(
    r"^\$\$ section=(?P<name>[a-z0-9_]+) pages=(?P<start>\d+)-(?P<end>\d+)$"
)
_ESCAPED_PREFIXES = ("#!", "@", "$$", "\\")


def _escape_line(line: str) -> str:
    return "\\" + line if line.startswith(_ESCAPED_PREFIXES) else line


def _unescape_line(line: str) -> str:
    if line.startswith("\\") and line[1:].startswith(_ESCAPED_PREFIXES):
        return line[1:]
    return line


def render_document(parsed: dict, sections: list[dict] | None = None) -> str:
    """Serialize a parsed record (and optional section cards) to SPDL text."""
    if sections is None:
        sections = [
            {
                "section": "body",
                "page_start": 1,
                "page_end": len(parsed.get("pages", [])) or 1,
                "text": parsed.get("text", ""),
            }
        ]
    meta = {
        "id": parsed.get("sha256", "")[:16],
        "sha256": parsed.get("sha256", ""),
        "title": collapse_ws(parsed.get("title") or parsed.get("name") or ""),
        "source": collapse_ws(parsed.get("source", "")),
        "license": collapse_ws(parsed.get("license", "")),
        "kind": collapse_ws(parsed.get("kind", "")),
        "chars": str(len(parsed.get("text", ""))),
        "sections": str(len(sections)),
    }

    lines = [HEADER]
    lines.extend(f"@{key} {value}".rstrip() for key, value in meta.items())
    for section in sections:
        lines.append(
            f"$$ section={section['section']} "
            f"pages={section['page_start']}-{section['page_end']}"
        )
        lines.extend(_escape_line(line) for line in section["text"].splitlines())
    lines.append(END)
    return "\n".join(lines) + "\n"


def parse_document(text: str) -> dict:
    """Parse SPDL text back into {format, meta, sections}."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != HEADER:
        raise ValueError("not a spindle document: missing '#!spindle v1' header")

    meta: dict[str, str] = {}
    sections: list[dict] = []
    current: dict | None = None
    closed = False

    for line in lines[1:]:
        if line == END:
            closed = True
            break
        section_match = _SECTION_RE.match(line)
        if section_match:
            current = {
                "section": section_match.group("name"),
                "page_start": int(section_match.group("start")),
                "page_end": int(section_match.group("end")),
                "lines": [],
            }
            sections.append(current)
            continue
        if current is not None:
            current["lines"].append(_unescape_line(line))
            continue
        meta_match = _META_RE.match(line)
        if meta_match:
            meta[meta_match.group("key")] = meta_match.group("value")
            continue
        raise ValueError(f"unexpected line before first section: {line!r}")

    if not closed:
        raise ValueError("not a spindle document: missing '#!end'")
    return {
        "format": FORMAT_NAME,
        "meta": meta,
        "sections": [
            {
                "section": section["section"],
                "page_start": section["page_start"],
                "page_end": section["page_end"],
                "text": "\n".join(section["lines"]),
            }
            for section in sections
        ],
    }


def format_all(
    *,
    limit: int | None = None,
    force: bool = False,
    combine: bool = False,
    store: Store | None = None,
) -> dict:
    """Convert every parsed document into an SPDL file plus an index."""
    store = store or Store()
    out_dir = config.PROCESSED / "spdl"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {"docs": 0, "skipped": 0, "sections": 0, "chars": 0}

    ledger = sorted(store.ledger.items())
    if limit is not None:
        ledger = ledger[:limit]

    combined_handle = None
    if combine:
        combined_path = config.PROCESSED / "corpus.spdl"
        combined_handle = combined_path.open("w", encoding="utf-8", newline="\n")
    try:
        with JsonlWriter(config.PROCESSED / "spdl.index.jsonl") as index:
            for sha, _entry in ledger:
                parsed = read_json_any(config.parsed_path(sha))
                if not parsed:
                    continue
                out_path = out_dir / f"{sha[:16]}.spdl"
                if out_path.exists() and not force and not combine:
                    stats["skipped"] += 1
                    continue
                sections = extract_sections(parsed.get("pages", []), doc=sha)
                rendered = render_document(parsed, sections)
                out_path.write_text(rendered, encoding="utf-8", newline="\n")
                if combined_handle is not None:
                    combined_handle.write(rendered)
                index.write(
                    {
                        "id": sha[:16],
                        "sha256": sha,
                        "path": str(out_path.relative_to(config.DATA)),
                        "sections": len(sections),
                        "chars": len(rendered),
                    }
                )
                stats["docs"] += 1
                stats["sections"] += len(sections)
                stats["chars"] += len(rendered)
    finally:
        if combined_handle is not None:
            combined_handle.close()

    write_json(config.PROCESSED / "spdl-stats.json", stats)
    print(
        f"format: {stats['docs']} docs -> SPDL, {stats['sections']} sections, "
        f"{stats['chars']} chars"
    )
    return stats
