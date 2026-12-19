# Data schema

All artifacts are JSONL (one JSON object per line) unless noted. Every record
keys documents by `sha256` of the raw bytes.

## Ledger - `data/ledger.jsonl`

```json
{
  "sha256": "9f...",
  "origin": "https://example.gov/manual.pdf",
  "license": "public-domain",
  "source": "nist",
  "title": "XR-200 servo drive manual",
  "kind": "pdf",
  "bytes": 204195,
  "tags": ["servo", "manual"],
  "retrieved_at": "2026-12-19T10:00:00Z"
}
```

## Parsed document - `data/parsed/<sha256>.json`

```json
{
  "sha256": "9f...",
  "kind": "pdf",
  "parser": "pymupdf",
  "meta": { "title": "XR-200 manual" },
  "pages": [{ "n": 1, "text": "..." }],
  "text": "...",
  "parsed_at": "2026-12-19T10:01:00Z"
}
```

## Corpus - `data/processed/corpus.jsonl`

Deduplicated, quality-filtered documents. `cluster` is the representative
sha256 of the near-duplicate cluster; `split` is assigned per cluster so
near-duplicates never leak across train/val/test.

```json
{
  "id": "9f3c2a1b...",
  "sha256": "9f...",
  "source": "nist",
  "license": "public-domain",
  "title": "XR-200 servo drive manual",
  "kind": "pdf",
  "pages": 42,
  "chars": 180234,
  "tokens_est": 45058,
  "cluster": "9f...",
  "split": "train",
  "quality": { "ascii_ratio": 0.99, "digit_ratio": 0.21, "unique_line_ratio": 0.63 }
}
```

## Specs - `data/processed/specs.jsonl`

One row per numeric specification found in text.

```json
{
  "doc": "9f...",
  "page": 3,
  "field": "voltage",
  "value": 24.0,
  "value_high": null,
  "unit": "V",
  "raw": "24 VDC",
  "context": "Input voltage: 24 VDC, rated 6.5 A",
  "confidence": 0.9
}
```

## Knowledge cards - `data/processed/cards.jsonl`

Section-level slices, the unit used for training and retrieval.

```json
{
  "doc": "9f...",
  "section": "specifications",
  "page_start": 2,
  "page_end": 4,
  "text": "Input voltage: 24 VDC ...",
  "chars": 3821
}
```

## Stats - `data/processed/stats.json`

Aggregate counts (documents, pages, tokens, licenses, sources, splits,
rejection reasons) written by `spindle build`.
