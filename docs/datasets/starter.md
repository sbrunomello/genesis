# Starter dataset card

- Dataset ID: `genesis-starter-1`.
- Language and categories: original English educational snippets on language, mathematics, logic, science, nature, objects, semantic relations, causality, dialogue and simple reasoning.
- Source: authored in `src/genesis/knowledge.py` specifically for this project; no external URLs or acquired third-party material.
- License: CC0-1.0 as recorded for project-authored content.
- Version: 1. The preparation command writes a deterministic manifest with per-document SHA-256, source, license, processing and disjoint train/validation/test document-level split assignments.
- Processing: Unicode NFKC normalization, trim, exact case-insensitive deduplication, then deterministic document split before tokenization.
- Restrictions: none beyond the project license statement. The tiny corpus is a pipeline fixture, not representative of general English.

Commands: `python -m genesis.cli prepare-data` then `python -m genesis.cli train-tokenizer`. Generated JSONL, versioned tokenizer and fingerprinted token ID cache files are under ignored `results/`.

## Import format

To import authorized records, pass `prepare-data --input path/to/source.jsonl --output results/datasets/imported`. Each JSONL line must include `document_id`, `category`, `text`, `source`, `license`, `version`, `obtained_utc`, and `redistribution`; `source_url` is optional and may be null. Import rejects missing provenance and records a source content hash before normalization/deduplication. The importer does not fetch the source or make a legal determination about a license.
