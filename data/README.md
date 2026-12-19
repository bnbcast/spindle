# data/

Working data directory, git-ignored. Created on first run:

- `inbox/` - drop documents here (treated as `internal` license)
- `manifests/` - JSONL manifests for `spindle collect`
- `raw/` - content-addressed store (`raw/<sha[:2]>/<sha256>.<ext>`)
- `parsed/` - parsed text JSON per document
- `processed/` - corpus, specs, cards, stats
- `quarantine/` - rejected documents and errors, with reasons
- `ledger.jsonl` - provenance ledger (origin, license, source, hash)

Nothing here should be committed except this README. See `docs/DATA.md`.
