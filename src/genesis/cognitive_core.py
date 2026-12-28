"""Small, architecture-independent structured cognition primitives."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

_ABSENT = object()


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
    max_semantic_facts: int = 1024
    max_contradictions_per_fact: int = 16
    legacy_receive_overwrite: bool = False
    _transaction_log: list[dict[str, Any]] | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if (
            not self.owner_id.strip()
            or min(self.max_episodes, self.max_semantic_facts, self.max_contradictions_per_fact) < 1
        ):
            raise ValueError("memory owner and positive retention capacities are required")

    def observe(self, item: Observation, at_step: int | None = None) -> None:
        """Keep a current evidence winner without discarding historical observations."""
        key = (item.subject, item.relation)
        record: dict[str, Any] | None = None
        if self._transaction_log is not None:
            evicted_key = (
                next(iter(self.semantic))
                if key not in self.semantic and len(self.semantic) >= self.max_semantic_facts
                else None
            )
            keys = [key] + ([evicted_key] if evicted_key is not None else [])
            record = {
                "item": item,
                "episode_removed": self.episodes[0]
                if len(self.episodes) >= self.max_episodes
                else _ABSENT,
                "episode_added": False,
                "semantic_before": {
                    fact_key: self.semantic.get(fact_key, _ABSENT) for fact_key in keys
                },
                "contradictions_before": {
                    fact_key: self.contradictions[fact_key].copy()
                    if fact_key in self.contradictions
                    else _ABSENT
                    for fact_key in keys
                },
                "evicted_key": evicted_key,
                "evicted_contradiction_position": (
                    list(self.contradictions).index(evicted_key)
                    if evicted_key is not None and evicted_key in self.contradictions
                    else None
                ),
            }
            self._transaction_log.append(record)
        if len(self.episodes) >= self.max_episodes:
            self.episodes.pop(0)
        self.episodes.append(item)
        if record is not None:
            record["episode_added"] = True
        as_of = at_step if at_step is not None else item.received_step or item.observed_step
        if self.legacy_receive_overwrite:
            if key not in self.semantic and len(self.semantic) >= self.max_semantic_facts:
                oldest = next(iter(self.semantic))
                del self.semantic[oldest]
                self.contradictions.pop(oldest, None)
            self.semantic[key] = item
            return
        current = self.semantic.get(key)
        if current is None:
            if len(self.semantic) >= self.max_semantic_facts:
                oldest = next(iter(self.semantic))
                del self.semantic[oldest]
                self.contradictions.pop(oldest, None)
            self.semantic[key] = item
            return
        if current.value == item.value:
            if _evidence_rank(item, as_of) > _evidence_rank(current, as_of):
                self.semantic[key] = item
            return
        self.contradictions.setdefault(key, []).append(item)
        if len(self.contradictions[key]) > self.max_contradictions_per_fact:
            del self.contradictions[key][
                : len(self.contradictions[key]) - self.max_contradictions_per_fact
            ]
        if _evidence_rank(item, as_of) > _evidence_rank(current, as_of):
            self.contradictions[key].append(current)
            if len(self.contradictions[key]) > self.max_contradictions_per_fact:
                del self.contradictions[key][
                    : len(self.contradictions[key]) - self.max_contradictions_per_fact
                ]
            self.semantic[key] = item

    def begin_transaction(self) -> None:
        """Enable an undo journal for bounded episodic and semantic updates."""
        if self._transaction_log is not None:
            raise RuntimeError("memory transaction is already active")
        self._transaction_log = []

    def commit_transaction(self) -> None:
        """Discard memory undo records after the containing world round commits."""
        self._transaction_log = None

    def rollback_transaction(self) -> None:
        """Undo observations made since begin_transaction without copying whole memories."""
        if self._transaction_log is None:
            return
        for record in reversed(self._transaction_log):
            if record["episode_added"]:
                if self.episodes and self.episodes[-1] is record["item"]:
                    self.episodes.pop()
            if record["episode_removed"] is not _ABSENT:
                self.episodes.insert(0, record["episode_removed"])
            for key, old_item in record["semantic_before"].items():
                if old_item is _ABSENT:
                    self.semantic.pop(key, None)
                else:
                    self.semantic[key] = old_item
            for key, old_items in record["contradictions_before"].items():
                if old_items is _ABSENT:
                    self.contradictions.pop(key, None)
                elif key in self.contradictions:
                    self.contradictions[key][:] = old_items
                else:
                    self.contradictions[key] = old_items.copy()
            evicted_key = record["evicted_key"]
            if evicted_key is not None:
                restored = {evicted_key: record["semantic_before"][evicted_key]}
                restored.update(self.semantic)
                self.semantic.clear()
                self.semantic.update(restored)
                old_position = record["evicted_contradiction_position"]
                if old_position is not None and evicted_key in self.contradictions:
                    items = list(self.contradictions.items())
                    restored_item = next(item for item in items if item[0] == evicted_key)
                    items = [item for item in items if item[0] != evicted_key]
                    items.insert(min(old_position, len(items)), restored_item)
                    self.contradictions.clear()
                    self.contradictions.update(items)
        self._transaction_log = None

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
        self.observe(
            received,
            at_step=received_step if received_step is not None else received.received_step,
        )
        if self.legacy_receive_overwrite:
            self.semantic[(received.subject, received.relation)] = received

    def to_document(self) -> dict[str, object]:
        return {
            "owner_id": self.owner_id,
            "max_episodes": self.max_episodes,
            "max_semantic_facts": self.max_semantic_facts,
            "max_contradictions_per_fact": self.max_contradictions_per_fact,
            "legacy_receive_overwrite": self.legacy_receive_overwrite,
            "episodes": [asdict(item) for item in self.episodes],
            # This list's order is the semantic eviction order. Keep it explicit in JSON.
            "semantic": [asdict(item) for item in self.semantic.values()],
            "contradictions": {
                f"{subject}\u001f{relation}": [asdict(item) for item in items]
                for (subject, relation), items in self.contradictions.items()
            },
            "contradiction_order": [
                f"{subject}\u001f{relation}" for subject, relation in self.contradictions
            ],
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> IndividualMemory:
        memory = cls(
            str(document["owner_id"]),
            max_episodes=int(document.get("max_episodes", 4096)),
            max_semantic_facts=int(document.get("max_semantic_facts", 1024)),
            max_contradictions_per_fact=int(document.get("max_contradictions_per_fact", 16)),
            legacy_receive_overwrite=bool(document.get("legacy_receive_overwrite", False)),
        )
        for raw in document.get("episodes", []):
            memory.observe(_observation_from_document(raw))
        if "semantic" in document:
            serialized_semantic = {
                (item.subject, item.relation): item
                for item in (_observation_from_document(raw) for raw in document["semantic"])
            }
            memory.semantic = dict(list(serialized_semantic.items())[-memory.max_semantic_facts :])
        raw_contradictions = document.get("contradictions", {})
        if isinstance(raw_contradictions, dict):
            order = document.get("contradiction_order")
            if order is not None:
                if not isinstance(order, list):
                    raise ValueError("memory snapshot contradiction order must be a sequence")
                ordered_keys = [str(key) for key in order]
                raw_keys = {str(key) for key in raw_contradictions}
                if len(ordered_keys) != len(set(ordered_keys)) or set(ordered_keys) != raw_keys:
                    raise ValueError("memory snapshot contradiction order does not match entries")
            else:
                ordered_keys = [str(key) for key in raw_contradictions]
            for key in ordered_keys:
                items = raw_contradictions[key]
                subject, relation = str(key).split("\u001f", 1)
                memory.contradictions[(subject, relation)] = [
                    _observation_from_document(raw) for raw in items
                ]
                memory.contradictions[(subject, relation)] = memory.contradictions[
                    (subject, relation)
                ][-memory.max_contradictions_per_fact :]
        return memory


def _evidence_rank(item: Observation, at_step: int) -> tuple[int, int, int, float, int]:
    active = item.valid_until_step is None or at_step <= item.valid_until_step
    return (
        int(active),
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
