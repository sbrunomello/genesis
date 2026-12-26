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
    source_url: str | None = None
    obtained_utc: str = "project-authored"
    redistribution: str = "original project content; redistributable under CC0-1.0"


@dataclass(frozen=True, slots=True)
class KnowledgeProbe:
    probe_id: str
    source_document_id: str
    category: str
    direct_question: str
    rephrased_question: str
    expected_term: str
    source: str = "Genesis original experimental knowledge probe"
    license: str = "CC0-1.0; created for this project"
    version: str = "1"
    source_url: str | None = None
    obtained_utc: str = "project-authored"
    redistribution: str = "original project content; redistributable under CC0-1.0"
    training_exposure: str = "not_assessed"
    exposure_document_ids: tuple[str, ...] = ()
    exposure_notes: str = ""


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


STARTER_KNOWLEDGE_PROBES = (
    KnowledgeProbe(
        "moon-reflection",
        "nature-02",
        "nature",
        "What reflects sunlight? Answer:",
        "Which celestial body reflects light from the Sun? Answer:",
        "moon",
        training_exposure="present_in_training",
        exposure_document_ids=("dialogue-02",),
        exposure_notes="dialogue-02 states that the Moon reflects sunlight.",
    ),
    KnowledgeProbe(
        "cup-capacity",
        "objects-01",
        "objects",
        "What can a cup hold? Answer:",
        "Which kind of material can fit inside a cup? Answer:",
        "liquid",
        training_exposure="not_found_in_training",
        exposure_notes=(
            "The cup-holds-liquid relation was not found in the linguistic training split."
        ),
    ),
    KnowledgeProbe(
        "water-vapor-cooling",
        "science-01",
        "science",
        "What happens to water vapor when cooled? Answer:",
        "When cooled, what does water vapor become? Answer:",
        "condensation",
        training_exposure="not_found_in_training",
        exposure_notes=(
            "The water-vapor-condensation relation was not found in the linguistic training split."
        ),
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
                document.source_url,
                document.obtained_utc,
                document.redistribution,
            )
        )
    return result


def load_documents_jsonl(path: Path) -> list[Document]:
    """Import JSONL records only when text and source/licensing provenance are explicit."""
    documents: list[Document] = []
    required = {
        "document_id",
        "category",
        "text",
        "source",
        "license",
        "version",
        "obtained_utc",
        "redistribution",
    }
    allowed = required | {"source_url"}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number} of {path}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"document on line {line_number} must be a JSON object")
        missing = required - payload.keys()
        unknown = payload.keys() - allowed
        if missing or unknown:
            raise ValueError(
                f"invalid provenance on line {line_number}; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        string_fields = required - {"text"}
        if any(
            not isinstance(payload[key], str) or not payload[key].strip() for key in string_fields
        ):
            raise ValueError(
                f"source and licensing fields must be non-empty strings on line {line_number}"
            )
        if not isinstance(payload["text"], str) or not payload["text"].strip():
            raise ValueError(f"text must be a non-empty string on line {line_number}")
        source_url = payload.get("source_url")
        if source_url is not None and not isinstance(source_url, str):
            raise ValueError(f"source_url must be a string or null on line {line_number}")
        documents.append(
            Document(
                payload["document_id"],
                payload["category"],
                payload["text"],
                payload["source"],
                payload["license"],
                payload["version"],
                source_url,
                payload["obtained_utc"],
                payload["redistribution"],
            )
        )
    if not documents:
        raise ValueError(f"no documents found in {path}")
    return normalize_documents(documents)


def load_knowledge_probes_jsonl(path: Path) -> list[KnowledgeProbe]:
    """Load a separate, provenance-bearing experimental knowledge evaluation corpus."""
    required = {
        "probe_id",
        "source_document_id",
        "category",
        "direct_question",
        "rephrased_question",
        "expected_term",
        "source",
        "license",
        "version",
        "obtained_utc",
        "redistribution",
        "training_exposure",
        "exposure_notes",
    }
    allowed = required | {"source_url", "exposure_document_ids"}
    probes: list[KnowledgeProbe] = []
    seen_ids: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid JSON on line {line_number} of {path}") from error
        if not isinstance(payload, dict):
            raise ValueError(f"knowledge probe on line {line_number} must be a JSON object")
        missing, unknown = required - payload.keys(), payload.keys() - allowed
        if missing or unknown:
            raise ValueError(
                f"invalid knowledge-probe provenance on line {line_number}; "
                f"missing={sorted(missing)}, unknown={sorted(unknown)}"
            )
        if any(not isinstance(payload[key], str) or not payload[key].strip() for key in required):
            raise ValueError(
                f"knowledge-probe fields must be non-empty strings on line {line_number}"
            )
        source_url = payload.get("source_url")
        if source_url is not None and not isinstance(source_url, str):
            raise ValueError(f"source_url must be a string or null on line {line_number}")
        training_exposure = payload["training_exposure"]
        exposure_document_ids = payload.get("exposure_document_ids", [])
        if training_exposure not in {
            "present_in_training",
            "not_found_in_training",
            "not_assessed",
        }:
            raise ValueError(f"unsupported training exposure on line {line_number}")
        if not isinstance(exposure_document_ids, list) or any(
            not isinstance(item, str) or not item for item in exposure_document_ids
        ):
            raise ValueError(f"exposure_document_ids must be a string list on line {line_number}")
        if training_exposure == "present_in_training" and not exposure_document_ids:
            raise ValueError(
                f"present training exposure requires evidence IDs on line {line_number}"
            )
        if training_exposure != "present_in_training" and exposure_document_ids:
            raise ValueError(
                f"only present training exposure may name evidence IDs on line {line_number}"
            )
        probe_id = payload["probe_id"]
        if probe_id in seen_ids:
            raise ValueError(f"duplicate knowledge probe ID on line {line_number}: {probe_id}")
        seen_ids.add(probe_id)
        probes.append(
            KnowledgeProbe(
                probe_id,
                payload["source_document_id"],
                payload["category"],
                payload["direct_question"],
                payload["rephrased_question"],
                payload["expected_term"],
                payload["source"],
                payload["license"],
                payload["version"],
                source_url,
                payload["obtained_utc"],
                payload["redistribution"],
                training_exposure,
                tuple(exposure_document_ids),
                payload["exposure_notes"],
            )
        )
    if not probes:
        raise ValueError(f"no knowledge probes found in {path}")
    return probes


def split_documents(
    documents: list[Document],
    seed: int = 17,
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
) -> dict[str, list[Document]]:
    if (
        not 0 < validation_fraction < 1
        or not 0 < test_fraction < 1
        or validation_fraction + test_fraction >= 1
        or len(documents) < 3
    ):
        raise ValueError("need at least three documents and valid validation/test fractions")
    unique = normalize_documents(documents)
    if len(unique) < 3:
        raise ValueError("need at least three unique documents")
    shuffled = list(unique)
    random.Random(seed).shuffle(shuffled)
    validation_count = max(1, round(len(shuffled) * validation_fraction))
    test_count = max(1, round(len(shuffled) * test_fraction))
    while validation_count + test_count >= len(shuffled):
        if validation_count >= test_count and validation_count > 1:
            validation_count -= 1
        elif test_count > 1:
            test_count -= 1
        else:
            raise ValueError("not enough unique documents for train/validation/test splits")
    validation = shuffled[:validation_count]
    test = shuffled[validation_count : validation_count + test_count]
    excluded_ids = {item.document_id for item in validation + test}
    return {
        "validation": validation,
        "test": test,
        "train": [item for item in shuffled if item.document_id not in excluded_ids],
    }


def write_dataset(
    directory: Path,
    documents: list[Document],
    seed: int = 17,
    dataset_id: str = "genesis-starter-2",
    knowledge_probes: tuple[KnowledgeProbe, ...] | list[KnowledgeProbe] = (),
) -> dict[str, object]:
    splits = split_documents(documents, seed)
    test_ids = {item.document_id for item in splits["test"]}
    if any(probe.source_document_id not in test_ids for probe in knowledge_probes):
        raise ValueError(
            "every experimental knowledge probe must reference a held-out test document"
        )
    train_ids = {item.document_id for item in splits["train"]}
    if any(not set(probe.exposure_document_ids).issubset(train_ids) for probe in knowledge_probes):
        raise ValueError("knowledge exposure evidence must reference documents in the train split")
    if any(
        probe.training_exposure
        not in {"present_in_training", "not_found_in_training", "not_assessed"}
        or not probe.exposure_notes.strip()
        for probe in knowledge_probes
    ):
        raise ValueError("every knowledge probe requires a valid exposure status and note")
    if any(
        (probe.training_exposure == "present_in_training") != bool(probe.exposure_document_ids)
        for probe in knowledge_probes
    ):
        raise ValueError("only present training exposure may name evidence document IDs")
    directory.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, object] = {
        "manifest_version": 2,
        "dataset_id": dataset_id,
        "seed": seed,
        "source_records": [
            {
                "document_id": item.document_id,
                "category": item.category,
                "source": item.source,
                "url": item.source_url,
                "license": item.license,
                "version": item.version,
                "obtained_utc": item.obtained_utc,
                "sha256": hashlib.sha256(item.text.encode()).hexdigest(),
                "processing": "NFKC normalization, whitespace trim, exact case-insensitive deduplication",  # noqa: E501 -- corpus text is intentionally kept as a complete sentence.
                "redistribution": item.redistribution,
            }
            for item in documents
        ],
        "splits": {name: [item.document_id for item in items] for name, items in splits.items()},
        "corpora": {
            "linguistic": "train.jsonl, validation.jsonl, and test.jsonl; only train.jsonl is tokenized for optimization.",  # noqa: E501
            "experimental_knowledge": {
                "file": "knowledge-test.jsonl",
                "probe_ids": [probe.probe_id for probe in knowledge_probes],
                "sha256": hashlib.sha256(
                    "".join(
                        json.dumps(
                            {
                                "probe_id": probe.probe_id,
                                "source_document_id": probe.source_document_id,
                                "category": probe.category,
                                "direct_question": probe.direct_question,
                                "rephrased_question": probe.rephrased_question,
                                "expected_term": probe.expected_term,
                                "source": probe.source,
                                "license": probe.license,
                                "version": probe.version,
                                "source_url": probe.source_url,
                                "obtained_utc": probe.obtained_utc,
                                "redistribution": probe.redistribution,
                                "training_exposure": probe.training_exposure,
                                "exposure_document_ids": list(probe.exposure_document_ids),
                                "exposure_notes": probe.exposure_notes,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                        for probe in knowledge_probes
                    ).encode("utf-8")
                ).hexdigest(),
            },
        },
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
                        "source_url": item.source_url,
                        "obtained_utc": item.obtained_utc,
                        "redistribution": item.redistribution,
                    },
                    ensure_ascii=False,
                )
                + "\n"
                for item in items
            ),
            encoding="utf-8",
        )
    knowledge_path = directory / "knowledge-test.jsonl"
    knowledge_path.write_text(
        "".join(
            json.dumps(
                {
                    "probe_id": probe.probe_id,
                    "source_document_id": probe.source_document_id,
                    "category": probe.category,
                    "direct_question": probe.direct_question,
                    "rephrased_question": probe.rephrased_question,
                    "expected_term": probe.expected_term,
                    "source": probe.source,
                    "license": probe.license,
                    "version": probe.version,
                    "source_url": probe.source_url,
                    "obtained_utc": probe.obtained_utc,
                    "redistribution": probe.redistribution,
                    "training_exposure": probe.training_exposure,
                    "exposure_document_ids": list(probe.exposure_document_ids),
                    "exposure_notes": probe.exposure_notes,
                },
                ensure_ascii=False,
            )
            + "\n"
            for probe in knowledge_probes
        ),
        encoding="utf-8",
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return manifest
