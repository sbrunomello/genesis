"""Small, architecture-independent structured cognition primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any


@dataclass(frozen=True, slots=True)
class Observation:
    source: str
    subject: str
    relation: str
    value: str
    confidence: float = 1.0
    observed_step: int = 0
    received_step: int | None = None
    observer_id: str | None = None
    source_agent: str | None = None
    direct: bool = True
    provenance: tuple[str, ...] = ()
    valid_until_step: int | None = None

    def __post_init__(self) -> None:
        if not all(item.strip() for item in (self.source, self.subject, self.relation, self.value)):
            raise ValueError("observation fields must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between zero and one")
        if self.observed_step < 0 or (self.received_step is not None and self.received_step < 0):
            raise ValueError("observation steps must be non-negative")
        if self.valid_until_step is not None and self.valid_until_step < self.observed_step:
            raise ValueError("valid_until_step cannot precede the observation")
        if self.observer_id is not None and not self.observer_id.strip():
            raise ValueError("observer_id must be non-empty when provided")
        if self.source_agent is not None and not self.source_agent.strip():
            raise ValueError("source_agent must be non-empty when provided")
        if not isinstance(self.provenance, tuple):
            object.__setattr__(self, "provenance", tuple(self.provenance))


@dataclass(slots=True)
class IndividualMemory:
    """Owner-scoped episodes and a provenance-aware current semantic view."""

    owner_id: str
    episodes: list[Observation] = field(default_factory=list)
    semantic: dict[tuple[str, str], Observation] = field(default_factory=dict)
    contradictions: dict[tuple[str, str], list[Observation]] = field(default_factory=dict)
    max_episodes: int = 4096
    legacy_receive_overwrite: bool = False

    def __post_init__(self) -> None:
        if not self.owner_id.strip() or self.max_episodes < 1:
            raise ValueError("memory owner and positive episode capacity are required")

    def observe(self, item: Observation) -> None:
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(item)
        key = (item.subject, item.relation)
        if self.legacy_receive_overwrite:
            self.semantic[key] = item
            return
        current = self.semantic.get(key)
        if current is None:
            self.semantic[key] = item
            return
        if current.value == item.value:
            if _evidence_rank(item) > _evidence_rank(current):
                self.semantic[key] = item
            return
        self.contradictions.setdefault(key, []).append(item)
        if _evidence_rank(item) > _evidence_rank(current):
            self.contradictions[key].append(current)
            self.semantic[key] = item

    def query(
        self, subject: str, relation: str, at_step: int | None = None, include_stale: bool = False
    ) -> str | None:
        item = self.semantic.get((subject, relation))
        if item is None:
            return None
        if (
            at_step is not None
            and item.valid_until_step is not None
            and at_step > item.valid_until_step
            and not include_stale
        ):
            return None
        return item.value

    def current_entries(self, at_step: int) -> tuple[tuple[Observation, bool], ...]:
        """Return latest semantic evidence with an explicit temporal-validity flag."""
        return tuple(
            (item, item.valid_until_step is None or at_step <= item.valid_until_step)
            for _, item in sorted(self.semantic.items())
        )

    def receive(
        self, item: Observation, authorized_sender: str, received_step: int | None = None
    ) -> None:
        if not authorized_sender.strip():
            raise ValueError("authorized sender is required")
        received = replace(
            item,
            source=f"message:{authorized_sender}:{item.source}",
            received_step=item.received_step if received_step is None else received_step,
            source_agent=authorized_sender,
            direct=False,
            provenance=tuple(dict.fromkeys((*item.provenance, authorized_sender))),
        )
        self.observe(received)
        if self.legacy_receive_overwrite:
            self.semantic[(received.subject, received.relation)] = received

    def to_document(self) -> dict[str, object]:
        return {
            "owner_id": self.owner_id,
            "max_episodes": self.max_episodes,
            "legacy_receive_overwrite": self.legacy_receive_overwrite,
            "episodes": [asdict(item) for item in self.episodes],
            "semantic": [asdict(item) for _, item in sorted(self.semantic.items())],
            "contradictions": {
                f"{subject}\u001f{relation}": [asdict(item) for item in items]
                for (subject, relation), items in self.contradictions.items()
            },
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> IndividualMemory:
        memory = cls(
            str(document["owner_id"]),
            max_episodes=int(document.get("max_episodes", 4096)),
            legacy_receive_overwrite=bool(document.get("legacy_receive_overwrite", False)),
        )
        for raw in document.get("episodes", []):
            memory.observe(_observation_from_document(raw))
        if "semantic" in document:
            memory.semantic = {
                (item.subject, item.relation): item
                for item in (_observation_from_document(raw) for raw in document["semantic"])
            }
        raw_contradictions = document.get("contradictions", {})
        if isinstance(raw_contradictions, dict):
            for key, items in raw_contradictions.items():
                subject, relation = str(key).split("\u001f", 1)
                memory.contradictions[(subject, relation)] = [
                    _observation_from_document(raw) for raw in items
                ]
        return memory


def _evidence_rank(item: Observation) -> tuple[int, int, float, int]:
    return (
        item.observed_step,
        int(item.direct),
        item.confidence,
        item.received_step if item.received_step is not None else item.observed_step,
    )


def _observation_from_document(raw: object) -> Observation:
    if not isinstance(raw, dict):
        raise ValueError("memory snapshot contains a malformed observation")
    data = dict(raw)
    if "provenance" in data:
        data["provenance"] = tuple(data["provenance"])
    return Observation(**data)
