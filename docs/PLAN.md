# Plan

Roadmap for Spindle (working title): a manufacturing corpus, extraction, and model pipeline.

## Phase 0 - pipeline (this repo, now)

- [x] Content-addressed raw store + provenance ledger
- [x] Manifest-driven collector (license allowlist, robots.txt, polite delay)
- [x] Parser (PDF / text / HTML) with page map
- [x] Quality filter and near-duplicate clustering
- [x] Spec + section extraction into JSONL
- [x] Corpus builder with cluster-disjoint train/val/test splits
- [x] SPDL document format (round-trippable) and compact gzip shards
- [x] Discovery from rights-safe public APIs (NTRS, OSTI, archive.org)
- [x] Zero-dependency test suite

## Phase 1 - seed corpus

Target: first 1,000 documents, then 10,000.

- Get one manufacturing data partner (factory, machine builder, or maintenance provider).
- Ingest their manuals + machine logs under a written data agreement.
- Add rights-safe public sources (public-domain standards, government publications,
  open datasets such as published PHM/tool-wear corpora).
- Hand-label 200 examples for the first eval.

`spindle discover` writes manifests from public APIs (NTRS, OSTI, Internet Archive
government collections) with license tags; `spindle collect` fetches them.

## Scaling to 1M documents

The binding constraints are rights, disk, and politeness - not code.

- **Rights.** Public sources get us to the low tens of thousands (NASA/DOE/archive.org).
  1M datasheets requires manufacturer partnerships or licensed corpora; vendor
  datasheets are copyrighted and cannot be bulk-scraped (see `docs/DATA.md`).
- **Disk.** Raw PDFs at ~2 MB/doc are ~2 TB for 1M. Keeping only parsed text
  (`parse --prune-raw`, gzipped JSON at ~10-50 KB/doc) brings that to ~10-50 GB,
  plus ~5-10 GB for cards/specs. The raw store is a cache, not an archive.
- **Throughput.** At a polite 0.5 s/request, fetching 1M documents is ~6 days of
  wall clock; parsing with PyMuPDF is minutes per thousand.
- **Pipeline.** Dedup/LSH is fine to ~100k docs; for 1M swap in a sketch backend
  (`datasketch`) or a Spark job - record shapes stay the same.


## Phase 2 - eval + baseline

- Manufacturing eval set: spec extraction, fault diagnosis, maintenance Q&A.
- Baseline: off-the-shelf small model vs. our fine-tuned model.

## Phase 3 - model

- Fine-tune an open-weight base model on the corpus.
- Distill to a small deployable model; publish the eval report.

## Phase 4 - demo app

- React + Vite + TypeScript explorer, in the spirit of Schemarick:
  search the corpus, inspect a document, see extracted specs, query the model.

## Non-goals (for now)

- Scraping vendor datasheets at bulk without permission. See `docs/DATA.md`.
- Building a general-purpose chatbot.
