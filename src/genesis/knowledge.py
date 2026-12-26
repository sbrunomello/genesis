"""Curated, original starter corpus and document-level reproducible splits."""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class Document:
    document_id: str
    category: str
    text: str
    source: str = "Genesis original experimental content"
    license: str = "CC0-1.0; created for this project"
    version: str = "1"


STARTER_DOCUMENTS = (
    Document(
        "language-01",
        "language",
        "A seed is a number used to reproduce a randomized experiment. A clear sentence has a subject and a predicate.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "math-01",
        "mathematics",
        "A triangle has three sides. The sum of two and three is five. If x is four, then x plus one equals five.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "logic-01",
        "logic",
        "All squares have four sides. This shape is a square. Therefore this shape has four sides. A conclusion follows from premises only when the inference is valid.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "science-01",
        "science",
        "Water freezes near zero degrees Celsius at standard pressure. Heating liquid water can cause evaporation. Cooling water vapor can cause condensation.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "nature-01",
        "nature",
        "Plants use light, water, and carbon dioxide to make sugars through photosynthesis. Roots can absorb water from soil.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "objects-01",
        "objects",
        "A key is a small object that can open a compatible lock. A cup can hold liquid. Wood is a material obtained from trees.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "relations-01",
        "relations",
        "A parent is older than their child in ordinary family relations. A wheel is a part of a bicycle. Birds are animals, but not every animal is a bird.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "cause-01",
        "causality",
        "When a solid is heated, its particles usually move more. A shadow appears when an object blocks light from reaching a surface.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "dialogue-01",
        "dialogue",
        "Question: What do roots absorb? Answer: Roots can absorb water from soil. Question: What blocks light? Answer: An object can block light and make a shadow.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "reason-01",
        "reasoning",
        "Mina has three red blocks and two blue blocks. She has five blocks in total because three plus two equals five.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "language-02",
        "language",
        "An observation records what was measured. An explanation proposes why an observation occurred. These are related but different kinds of statements.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "math-02",
        "mathematics",
        "An even integer can be divided by two with no remainder. Six is even because six divided by two is three.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "logic-02",
        "logic",
        "If every mammal breathes air and a whale is a mammal, then a whale breathes air. The conclusion uses the stated premises.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "science-02",
        "science",
        "A controlled experiment changes a selected variable while keeping other relevant conditions stable. Repeated measurements help describe variation.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "nature-02",
        "nature",
        "The Moon reflects sunlight. It does not produce visible light through the same process as a star.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "objects-02",
        "objects",
        "A thermometer measures temperature. A ruler measures length. Using the appropriate instrument makes a measurement interpretable.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "relations-02",
        "relations",
        "A seed can grow into a plant under suitable conditions. A plant can produce seeds, but a seed and a plant are different stages.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "cause-02",
        "causality",
        "Rain can make a dry path wet. A wet path does not by itself prove that rain occurred, because other causes are possible.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "dialogue-02",
        "dialogue",
        "Question: What does a ruler measure? Answer: A ruler measures length. Question: Does the Moon make sunlight? Answer: No, the Moon reflects sunlight.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
    Document(
        "reason-02",
        "reasoning",
        "A box contains four green balls. If one green ball is removed, three green balls remain. This result follows by subtracting one from four.",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
    ),
)


def normalize_documents(documents: list[Document]) -> list[Document]:
    result: list[Document] = []
    seen: set[str] = set()
    for document in documents:
        text = unicodedata.normalize("NFKC", document.text).strip()
        if not document.document_id.strip() or not text:
            continue
        digest = hashlib.sha256(text.casefold().encode("utf-8")).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        result.append(
            Document(
                document.document_id,
                document.category,
                text,
                document.source,
                document.license,
                document.version,
            )
        )
    return result


def split_documents(
    documents: list[Document], seed: int = 17, validation_fraction: float = 0.2
) -> dict[str, list[Document]]:
    if not 0 < validation_fraction < 1 or len(documents) < 2:
        raise ValueError("need at least two documents and a validation fraction in (0, 1)")
    unique = normalize_documents(documents)
    if len(unique) < 2:
        raise ValueError("need at least two unique documents")
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    validation_count = min(len(shuffled) - 1, max(1, round(len(shuffled) * validation_fraction)))
    validation = shuffled[:validation_count]
    validation_ids = {item.document_id for item in validation}
    return {
        "validation": validation,
        "train": [item for item in shuffled if item.document_id not in validation_ids],
    }


def write_dataset(directory: Path, documents: list[Document], seed: int = 17) -> dict[str, object]:
    splits = split_documents(documents, seed)
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "dataset_id": "genesis-starter-1",
        "seed": seed,
        "source_records": [
            {
                "document_id": item.document_id,
                "category": item.category,
                "source": item.source,
                "url": None,
                "license": item.license,
                "version": item.version,
                "obtained_utc": "project-authored",
                "sha256": hashlib.sha256(item.text.encode()).hexdigest(),
                "processing": "NFKC normalization, whitespace trim, exact case-insensitive deduplication",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
                "redistribution": "original project content; redistributable under CC0-1.0",
            }
            for item in normalize_documents(documents)
        ],
        "splits": {name: [item.document_id for item in items] for name, items in splits.items()},
    }
    for name, items in splits.items():
        (directory / f"{name}.jsonl").write_text(
            "".join(
                json.dumps(
                    item.__dict__
                    if hasattr(item, "__dict__")
                    else {
                        "document_id": item.document_id,
                        "category": item.category,
                        "text": item.text,
                        "source": item.source,
                        "license": item.license,
                        "version": item.version,
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for item in items
            ),
            encoding="utf-8",
        )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
