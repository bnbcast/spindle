# data/

Working data directory, git-ignored. Created on first run:

- `inbox/` - drop documents here (treated as `internal` license)
- `manifests/` - JSONL manifests for `spindle collect`
- `raw/` - content-addressed store (`raw/<sha[:2]>/<sha256>.<ext>`), a cache that
  `parse --prune-raw` can delete once the text is parsed
- `parsed/` - parsed text JSON per document, gzipped (`<sha256>.json.gz`)
- `processed/` - corpus, specs, cards, stats
- `quarantine/` - rejected documents and errors, with reasons
- `ledger.jsonl` - provenance ledger (origin, license, source, hash)

Nothing here should be committed except this README. See `docs/DATA.md`.
