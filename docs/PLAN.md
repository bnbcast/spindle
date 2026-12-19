# Plan

Roadmap for Spindle (working title): a manufacturing corpus, extraction, and model pipeline.

## Phase 0 - pipeline (this repo, now)

- [x] Content-addressed raw store + provenance ledger
- [x] Manifest-driven collector (license allowlist, robots.txt, polite delay)
- [x] Parser (PDF / text / HTML) with page map
- [x] Quality filter and near-duplicate clustering
- [x] Spec + section extraction into JSONL
- [x] Corpus builder with cluster-disjoint train/val/test splits
- [x] Zero-dependency test suite

## Phase 1 - seed corpus

Target: first 1,000 documents, then 10,000.

- Get one manufacturing data partner (factory, machine builder, or maintenance provider).
- Ingest their manuals + machine logs under a written data agreement.
- Add rights-safe public sources (public-domain standards, government publications,
  open datasets such as published PHM/tool-wear corpora).
- Hand-label 200 examples for the first eval.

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
