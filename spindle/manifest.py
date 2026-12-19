"""Manifest loading and validation.

A manifest is JSONL: one object per document origin.

    {"origin": "https://example.gov/manual.pdf", "license": "public-domain",
     "source": "nist", "title": "Servo drive manual", "kind": "auto",
     "tags": ["servo"]}

`license` is mandatory and must be in LICENSE_ALLOWLIST. See docs/DATA.md.
"""

from __future__ import annotations

from pathlib import Path

from .util import read_jsonl

LICENSE_ALLOWLIST = frozenset(
    {
        "public-domain",
        "cc0",
        "cc-by-4.0",
        "cc-by-sa-4.0",
        "mit",
        "apache-2.0",
        "partner",
        "internal",
    }
)

REQUIRED_FIELDS = ("origin", "license", "source")
VALID_KINDS = frozenset({"auto", "pdf", "text", "html", "json", "bin"})


class ManifestError(ValueError):
    """Raised when a manifest entry is malformed or not allowed."""


def load_manifest(path: str | Path) -> list[dict]:
    entries: list[dict] = []
    seen: set[str] = set()
    for lineno, row in enumerate(read_jsonl(path), start=1):
        if not isinstance(row, dict):
            raise ManifestError(f"{path}:{lineno}: entry must be an object")
        missing = [key for key in REQUIRED_FIELDS if not str(row.get(key, "")).strip()]
        if missing:
            raise ManifestError(f"{path}:{lineno}: missing required fields {missing}")
        license_tag = str(row["license"]).strip().lower()
        if license_tag not in LICENSE_ALLOWLIST:
            raise ManifestError(
                f"{path}:{lineno}: license {license_tag!r} not allowed "
                f"(see docs/DATA.md; allowed: {sorted(LICENSE_ALLOWLIST)})"
            )
        kind = str(row.get("kind", "auto")).strip().lower()
        if kind not in VALID_KINDS:
            raise ManifestError(f"{path}:{lineno}: invalid kind {kind!r}")
        origin = str(row["origin"]).strip()
        if origin in seen:
            continue
        seen.add(origin)
        entries.append(
            {
                "origin": origin,
                "license": license_tag,
                "source": str(row["source"]).strip(),
                "title": str(row.get("title", "")).strip(),
                "kind": kind,
                "tags": tuple(str(tag) for tag in (row.get("tags") or ())),
                "notes": str(row.get("notes", "")),
            }
        )
    return entries
