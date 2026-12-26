# Starter dataset card

- Dataset ID: `genesis-starter-1`.
- Language and categories: original English educational snippets on language, mathematics, logic, science, nature, objects, semantic relations, causality, dialogue and simple reasoning.
- Source: authored in `src/genesis/knowledge.py` specifically for this project; no external URLs or acquired third-party material.
- License: CC0-1.0 as recorded for project-authored content.
- Version: 1. The preparation command writes a deterministic manifest with per-document SHA-256, source, license, processing and document-level split assignments.
- Processing: Unicode NFKC normalization, trim, exact case-insensitive deduplication, then deterministic document split before tokenization.
- Restrictions: none beyond the project license statement. The tiny corpus is a pipeline fixture, not representative of general English.

Commands: `python -m genesis.cli prepare-data` then `python -m genesis.cli train-tokenizer`. Generated JSONL and tokenizer artifacts are under ignored `results/`.
