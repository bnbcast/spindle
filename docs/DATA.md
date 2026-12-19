# Data sourcing and licensing policy

This pipeline is built to stay on the right side of data rights. Every document
that enters the store must carry a license in its manifest entry.

## Allowed sources

| License tag     | Meaning                                                        |
| --------------- | -------------------------------------------------------------- |
| `public-domain` | Works in the public domain (US government publications, expired copyrights) |
| `cc0`           | Creative Commons Zero                                          |
| `cc-by-4.0`     | Creative Commons Attribution 4.0                               |
| `cc-by-sa-4.0`  | Creative Commons Attribution-ShareAlike 4.0                     |
| `mit` / `apache-2.0` | Permissively licensed code/data                            |
| `partner`       | Written data agreement with a manufacturer or data provider     |
| `internal`      | Our own generated or owned data (inbox drops, synthetic docs)   |

Anything else is rejected by `spindle.manifest.load_manifest`.

## Rules

1. **No bulk scraping of vendor datasheets.** Manufacturer PDFs are usually
   all-rights-reserved. Schemarick links them; Spindle does not redistribute them.
   Collect them only with permission (`partner`) or when a vendor publishes them
   under a permissive license.
2. **Provenance is mandatory.** The ledger (`data/ledger.jsonl`) records origin,
   license, source, retrieval time, and content hash for every document.
3. **Respect robots.txt** unless you operate the site yourself (`--ignore-robots`
   exists for sites you own or have permission to crawl).
4. **No personal data.** If a document contains names, emails, or customer data,
   quarantine it rather than ingest it.
5. **Deletion works.** Removing an entry from the ledger and raw store deletes
   the document from every downstream artifact on the next rebuild.

## Scale math for the 1M-document target

| Stage | Assumption | 1M docs |
| --- | --- | --- |
| Raw PDFs | ~2 MB average | ~2 TB |
| Parsed text JSON | ~50 KB average | ~50 GB |
| Tokens | ~25k tokens/doc | ~25B tokens |
| Deduped corpus | 70% kept | ~700k docs |

That is a multi-month effort dominated by rights clearance and parsing quality,
not download speed. Start with 1k, prove the pipeline, then scale.

## Storage layout

```
data/
  inbox/          local drops (own data)
  manifests/      JSONL manifests, one entry per origin
  raw/<aa>/<sha>  content-addressed documents (a cache; prunable)
  parsed/<sha>.json.gz  parsed text + page map (durable, gzipped)
  processed/      corpus / specs / cards / stats
  quarantine/     rejected or failed items with reasons
  ledger.jsonl    provenance ledger
```

The raw store is a cache, not the archive: `spindle parse --prune-raw` deletes a
source file after its text has been parsed successfully. Provenance stays in the
ledger, and the origin can always be re-fetched. Parsed text is gzipped (~5-10x
smaller than plain JSON), so 1M documents cost tens of GB instead of terabytes.
