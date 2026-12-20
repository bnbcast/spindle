"""Discover rights-safe documents from public APIs into manifest entries.

Discovery only *lists* documents; `spindle collect` fetches them and records
provenance in the ledger. Every entry carries an explicit license tag:

- NTRS (NASA): only records marked public distribution, no export control,
  no third-party material, and `GOV_PUBLIC_USE_PERMITTED` -> `public-domain`.
- OSTI (DOE): technical reports only -> `public-domain`.
- Internet Archive: curated US-government collections -> `public-domain`.

Manifest entries are JSONL, one object per document origin, matching
`spindle.manifest.load_manifest`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from .collect import USER_AGENT

NTRS_BASE = "https://ntrs.nasa.gov"
OSTI_BASE = "https://www.osti.gov"
ARCHIVE_BASE = "https://archive.org"

DEFAULT_ARCHIVE_COLLECTION = "nasa_techdocs"


def _get_json(url: str, timeout: int = 30, attempts: int = 3) -> Any:
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except Exception as exc:  # network flakes are common; back off and retry
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"request failed after {attempts} attempts: {url}: {last_error}")


def _entry(
    *,
    origin: str,
    license: str,
    source: str,
    title: str,
    kind: str = "auto",
    tags: tuple[str, ...] = (),
    notes: str = "",
) -> dict:
    return {
        "origin": origin,
        "license": license,
        "source": source,
        "title": title,
        "kind": kind,
        "tags": list(tags),
        "notes": notes,
    }


def discover_ntrs(query: str, limit: int) -> Iterator[dict]:
    """NASA technical reports; strict filter to US-government-owned records."""
    page_from = 0
    page_size = min(100, max(1, limit))
    emitted = 0
    while emitted < limit:
        url = f"{NTRS_BASE}/api/citations/search?" + urlencode(
            {"q": query, "page.size": page_size, "page.from": page_from}
        )
        results = _get_json(url).get("results") or []
        if not results:
            return
        for record in results:
            if emitted >= limit:
                return
            copyright_meta = record.get("copyright") or {}
            export_meta = record.get("exportControl") or {}
            if record.get("distribution") != "PUBLIC":
                continue
            if copyright_meta.get("determinationType") != "GOV_PUBLIC_USE_PERMITTED":
                continue
            if copyright_meta.get("containsThirdPartyMaterial"):
                continue
            if export_meta.get("isExportControl") not in (None, "NO"):
                continue
            pdf = None
            for download in record.get("downloads") or []:
                pdf = (download.get("links") or {}).get("pdf")
                if pdf:
                    break
            if not pdf:
                continue
            emitted += 1
            yield _entry(
                origin=NTRS_BASE + pdf,
                license="public-domain",
                source="ntrs",
                title=record.get("title") or "",
                kind="pdf",
                tags=("nasa",),
                notes=f"ntrs id {record.get('id')}",
            )
        page_from += len(results)


def discover_osti(query: str, limit: int) -> Iterator[dict]:
    """DOE technical reports from OSTI; fulltext links only."""
    rows = min(100, max(1, limit))
    page = 1
    emitted = 0
    while emitted < limit:
        url = f"{OSTI_BASE}/api/v1/records?" + urlencode({"q": query, "rows": rows, "page": page})
        records = _get_json(url)
        if not records:
            return
        for record in records:
            if emitted >= limit:
                return
            product = str(record.get("product_type") or "").lower()
            if "technical report" not in product:
                continue
            fulltext = None
            for link in record.get("links") or []:
                if link.get("rel") == "fulltext":
                    fulltext = link.get("href")
                    break
            if not fulltext:
                continue
            emitted += 1
            yield _entry(
                origin=fulltext,
                license="public-domain",
                source="osti",
                title=record.get("title") or "",
                kind="pdf",
                tags=("doe",),
                notes=f"osti id {record.get('osti_id')}",
            )
        page += 1


def discover(
    source: str,
    queries: list[str],
    limit: int,
    *,
    collection: str = DEFAULT_ARCHIVE_COLLECTION,
    text_only: bool = False,
    offset: int = 0,
) -> list[dict]:
    """Aggregate one source across queries, deduplicated by origin."""
    entries: list[dict] = []
    seen: set[str] = set()
    for query in queries:
        if source == "ntrs":
            found: Iterator[dict] = discover_ntrs(query, limit)
        elif source == "osti":
            found = discover_osti(query, limit)
        elif source == "archive":
            found = discover_archive(collection, limit, text_only=text_only, offset=offset)
        else:
            raise ValueError(f"unknown source: {source!r}")
        for entry in found:
            if entry["origin"] in seen:
                continue
            seen.add(entry["origin"])
            entries.append(entry)
    return entries


def discover_archive(
    collection: str = DEFAULT_ARCHIVE_COLLECTION,
    limit: int = 100,
    *,
    text_only: bool = False,
    max_bytes: int = 100 * 1024 * 1024,
    offset: int = 0,
) -> Iterator[dict]:
    """US-government Internet Archive collections; PDF or extracted text."""
    rows = min(100, max(1, limit))
    page = 1
    emitted = 0
    skipped = 0
    while emitted < limit:
        query = f"collection:{collection} AND mediatype:texts"
        url = f"{ARCHIVE_BASE}/advancedsearch.php?" + urlencode(
            {
                "q": query,
                "fl[]": ["identifier", "title"],
                "rows": rows,
                "page": page,
                "sort[]": "identifier asc",
                "output": "json",
            },
            doseq=True,
        )
        response = _get_json(url).get("response") or {}
        docs = response.get("docs") or []
        if not docs:
            return

        def fetch_meta(item: dict) -> tuple[str, dict | None]:
            identifier = item.get("identifier") or ""
            if not identifier:
                return "", None
            try:
                return identifier, _get_json(f"{ARCHIVE_BASE}/metadata/{identifier}", attempts=2)
            except RuntimeError:
                return identifier, None

        with ThreadPoolExecutor(max_workers=6) as pool:
            metas = dict(pool.map(fetch_meta, docs))

        for item in docs:
            if emitted >= limit:
                return
            if skipped < offset:
                skipped += 1
                continue
            identifier = item.get("identifier")
            if not identifier:
                continue
            meta = metas.get(identifier)
            if meta is None:
                continue
            chosen = None
            for file in meta.get("files") or []:
                name = file.get("name") or ""
                size = int(file.get("size") or 0)
                if size > max_bytes:
                    continue
                if text_only:
                    if name.endswith("_djvu.txt"):
                        chosen = (name, "text")
                        break
                elif file.get("format") == "Text PDF" or name.endswith(".pdf"):
                    chosen = (name, "pdf")
                    break
            if not chosen:
                continue
            name, kind = chosen
            emitted += 1
            yield _entry(
                origin=f"{ARCHIVE_BASE}/download/{identifier}/{name}",
                license="public-domain",
                source=f"archive-{collection}",
                title=item.get("title") or identifier,
                kind=kind,
                tags=("archive.org",),
                notes=f"archive.org item {identifier}",
            )
        page += 1
