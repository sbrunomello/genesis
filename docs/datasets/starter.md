# Starter dataset card

- Dataset ID: `genesis-starter-2`.
- Language and categories: original English educational snippets on language, mathematics, logic, science, nature, objects, semantic relations, causality, dialogue and simple reasoning.
- Experimental knowledge cases are stored separately in `knowledge-test.jsonl`. Each case includes direct and rephrased questions, an expected term, a source document ID that must belong to the held-out test split, and an explicit review of whether that relation was observed in training text. The cases are never tokenized into the training cache.
- Source: authored in `src/genesis/knowledge.py` specifically for this project; no external URLs or acquired third-party material.
- License: CC0-1.0 as recorded for project-authored content.
- Version: 2. The preparation command writes a deterministic manifest with per-document SHA-256, source, license, processing, disjoint train/validation/test document-level split assignments and a separately hashed knowledge-test corpus.
- Processing: Unicode NFKC normalization, trim, exact case-insensitive deduplication, then deterministic document split before tokenization.
- Restrictions: none beyond the project license statement. The tiny corpus is a pipeline fixture, not representative of general English.

Commands: `python -m genesis.cli prepare-data` then `python -m genesis.cli train-tokenizer`. Generated linguistic train/validation/test JSONL, separate knowledge-test JSONL, versioned tokenizer and fingerprinted token ID caches are under ignored `results/`. The manifest records the hash and test-document association of the knowledge corpus.

## Import format

To import authorized records, pass `prepare-data --input path/to/source.jsonl --output results/datasets/imported`. Each JSONL line must include `document_id`, `category`, `text`, `source`, `license`, `version`, `obtained_utc`, and `redistribution`; `source_url` is optional and may be null. Import rejects missing provenance and records a source content hash before normalization/deduplication. The importer does not fetch the source or make a legal determination about a license.

An independently selected knowledge evaluation corpus can be supplied with `prepare-data --knowledge-input path/to/knowledge-tests.jsonl`. Each line contains `probe_id`, `source_document_id`, `category`, `direct_question`, `rephrased_question`, `expected_term`, `training_exposure` (`present_in_training`, `not_found_in_training`, or `not_assessed`), `exposure_notes`, `source`, `license`, `version`, `obtained_utc`, and `redistribution`, with optional `source_url` and `exposure_document_ids`. Every referenced source document must be in the dataset test split; any cited exposure document must be in the train split. Knowledge cases are not made into language-model training examples.
