"""Small, architecture-independent structured cognition primitives."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class Observation:
    source: str
    subject: str
    relation: str
    value: str
    confidence: float = 1.0

    def __post_init__(self) -> None:
        if not all(item.strip() for item in (self.source, self.subject, self.relation, self.value)):
            raise ValueError("observation fields must be non-empty")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between zero and one")


@dataclass(slots=True)
class IndividualMemory:
    """Owner-scoped episodic observations and derived semantic facts."""

    owner_id: str
    episodes: list[Observation] = field(default_factory=list)
    semantic: dict[tuple[str, str], str] = field(default_factory=dict)

    def observe(self, item: Observation) -> None:
        self.episodes.append(item)
        self.semantic[(item.subject, item.relation)] = item.value

    def query(self, subject: str, relation: str) -> str | None:
        return self.semantic.get((subject, relation))

    def receive(self, item: Observation, authorized_sender: str) -> None:
        if not authorized_sender.strip():
            raise ValueError("authorized sender is required")
        self.observe(
            Observation(
                f"message:{authorized_sender}:{item.source}",
                item.subject,
                item.relation,
                item.value,
                item.confidence,
            )
        )
