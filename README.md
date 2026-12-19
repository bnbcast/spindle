# Spindle

**Manufacturing corpus pipeline** (working title) - collect rights-cleared documents,
parse them, extract specifications and section cards, deduplicate, and build
cluster-disjoint training splits. The first step toward a small vertical foundation
model for manufacturing.

Built in the spirit of [Schemarick](../Schemarick): a plain, testable core, docs that
explain every artifact, and zero heavyweight dependencies.

## What it does

```
manifest -> collect -> raw store (sha256) -> parse -> normalize -> extract -> build
                            |                                             |
                        ledger.jsonl                               corpus / specs / cards
                                                                          |
                                                              format (SPDL) -> pack (gzip shards)
```

- **Rights-safe intake**: every document carries a license from an allowlist
  (`public-domain`, `cc0`, `cc-by-4.0`, `partner`, `internal`, ...). See [docs/DATA.md](docs/DATA.md).
- **Content-addressed store**: identical files collapse to one `sha256`; the ledger
  records origin, license, source, and retrieval time.
- **Polite collector**: respects `robots.txt`, spaces requests, caps sizes, and
  quarantines failures instead of dying mid-crawl.
- **Parsers**: PDF (PyMuPDF, optional), HTML, text/JSON - with a page map and
  normalization (NFKC, dehyphenation, whitespace).
- **Extraction**: numeric specs (voltage, current, power, torque, speed, temperature
  ranges, pressure, mass, ...) normalized to canonical units, plus section cards
  (specifications, wiring, maintenance, troubleshooting, ...).
- **Dedup + splits**: bottom-k MinHash sketches cluster near-duplicates; splits are
  assigned per cluster so near-duplicates never leak across train/val/test.

## Quick start

```bash
python scripts/seed-demo.py
python -m spindle pipeline --manifest data/manifests/demo.jsonl
```

Collect from rights-safe public sources (NASA NTRS, DOE OSTI, Internet Archive
government collections):

```bash
python -m spindle discover --source ntrs --query "servo drive" --limit 50 --out data/manifests/ntrs.jsonl
python -m spindle collect --manifest data/manifests/ntrs.jsonl
```

Or step by step:

```bash
python -m spindle collect --manifest data/manifests/demo.jsonl
python -m spindle parse
python -m spindle extract
python -m spindle build --min-chars 100
python -m spindle format --combine
python -m spindle pack
python -m spindle report
```

Disk footprint: `format` rewrites documents as SPDL text, and `pack` writes
compact JSON into gzip shards. The corpus text compresses 3-6x; the raw PDFs
(usually 100x+ larger) can be pruned with `parse --prune-raw` once a parse is
verified, since the ledger keeps the origin and hash for re-fetching.

Drop your own documents in `data/inbox/` and run `python -m spindle inbox`.

PDF support: `pip install ".[pdf]"`.

## Tests

```bash
python -m unittest discover -s tests -v
```

35 tests: utilities, manifest validation, store, normalization, parser, dedupe,
extraction, SPDL round-trip, and an end-to-end pipeline run in a temp directory.

## Architecture

| Path | Role |
| --- | --- |
| `spindle/config.py` | Data directory layout (`SPINDLE_DATA_DIR` override) |
| `spindle/manifest.py` | Manifest validation + license allowlist |
| `spindle/collect.py` | Fetch local/remote origins into the store |
| `spindle/sources.py` | Discover documents from public APIs into manifests |
| `spindle/store.py` | Content-addressed raw store + provenance ledger |
| `spindle/parse.py` | PDF/HTML/text parsing with page maps |
| `spindle/normalize.py` | Text normalization + quality filters |
| `spindle/extract.py` | Spec + section extraction |
| `spindle/dedupe.py` | Bottom-k MinHash near-duplicate clustering |
| `spindle/build.py` | Corpus, splits, and stats |
| `spindle/spdl.py` | SPDL format (our line-oriented document format) |
| `spindle/pack.py` | Compact JSON records in reproducible gzip shards |
| `spindle/sources.py` | Discover public-domain documents from NTRS/OSTI/archive.org |
| `spindle/report.py` | Human-readable summary |
| `spindle/cli.py` | `python -m spindle ...` |
| `docs/` | [Plan](docs/PLAN.md), [data policy](docs/DATA.md), [schema](docs/SCHEMA.md) |
| `tests/` | Stdlib `unittest` suite + fixtures |
| `scripts/` | Demo seeder |
| `data/` | Working data (git-ignored), see [data/README.md](data/README.md) |

## Status

Phase 0 (pipeline) is working. Next: seed corpus with a manufacturing partner,
then the eval set and baseline model. The React demo app comes after the corpus.
See [docs/PLAN.md](docs/PLAN.md).

## License

MIT - see [LICENSE](LICENSE).
