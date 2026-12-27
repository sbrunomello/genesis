"""Independent per-agent tabular Q policy behind a small cognition contract."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Protocol

from genesis.world_contracts import AgentAction, WorldObservation


class IndividualPolicy(Protocol):
    """Policy interface consumed by a world without importing a model implementation."""

    def act(self, observation: WorldObservation, rng: random.Random) -> AgentAction: ...

    def learn(
        self,
        observation: WorldObservation,
        action: AgentAction,
        reward: float,
        next_observation: WorldObservation,
        step: int,
    ) -> None: ...

    def to_document(self) -> dict[str, Any]: ...


PolicyFactory = Any


@dataclass(slots=True)
class TabularQPolicy:
    learning_rate: float
    discount_factor: float
    exploration_rate: float
    movement_cost: int = 1
    collection_cost: int = 2
    communication_cost: int = 1
    communication_enabled: bool = True
    max_q_entries: int = 16_384
    max_experiences: int = 4096
    learning_enabled: bool = True
    q_values: dict[str, float] = field(default_factory=dict)
    experiences: list[dict[str, Any]] = field(default_factory=list)
    _transaction_log: list[dict[str, Any]] | None = field(default=None, init=False, repr=False)
    _transaction_decision_count: int | None = field(default=None, init=False, repr=False)
    _transaction_learned_q_decision_count: int | None = field(default=None, init=False, repr=False)
    _transaction_new_state_visits: list[str] = field(default_factory=list, init=False, repr=False)
    decision_count: int = field(default=0, init=False)
    learned_q_decision_count: int = field(default=0, init=False)
    learned_q_state_visits: set[str] = field(default_factory=set, init=False, repr=False)
    learned_q_state_keys: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0.0 <= self.exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")
        if min(self.movement_cost, self.collection_cost, self.communication_cost) < 0:
            raise ValueError("action costs must be non-negative")
        if min(self.max_q_entries, self.max_experiences) < 1:
            raise ValueError("policy retention limits must be positive")

    @staticmethod
    def state_key(observation: WorldObservation) -> str:
        """Encode local sensors and owner-scoped, authorized semantic knowledge."""
        visible = ",".join(
            f"{item.resource_id}:{item.units}" for item in observation.visible_resources
        )
        inventory = ",".join(f"{item.resource_id}:{item.units}" for item in observation.inventory)
        facts = []
        for known in observation.known_facts:
            if not known.active:
                continue
            item = known.observation
            age = max(0, observation.step - item.observed_step)
            age_bucket = 0 if age == 0 else 1 if age == 1 else 2 if age <= 3 else 3
            facts.append(
                f"{item.subject}:{item.relation}:{item.value}:"
                f"{int(item.direct)}:{age_bucket}:{item.confidence:.2f}"
            )
        return (
            f"resources={visible}|inventory={inventory}|knowledge={';'.join(sorted(facts))}|"
            f"energy={min(observation.energy, 3)}|"
            f"recipients={len(observation.authorized_recipients)}"
        )

    @staticmethod
    def action_key(action: AgentAction) -> str:
        fact = action.observation
        fact_key = f"{fact.subject}:{fact.relation}:{fact.value}" if fact is not None else ""
        return f"{action.kind}|{action.target or ''}|{fact_key}"

    def available_actions(self, observation: WorldObservation) -> tuple[AgentAction, ...]:
        actions = [AgentAction("wait")]
        if observation.energy >= self.movement_cost:
            actions.extend((AgentAction("move-left"), AgentAction("move-right")))
        if observation.energy >= self.collection_cost:
            actions.extend(
                AgentAction("collect", item.resource_id)
                for item in observation.visible_resources
                if item.units > 0
            )
        if observation.energy < observation.energy_capacity:
            actions.extend(
                AgentAction("use", item.resource_id)
                for item in observation.inventory
                if item.units > 0
            )
        active_facts = [item.observation for item in observation.known_facts if item.active]
        actions.extend(
            AgentAction("navigate", item.value, item)
            for item in active_facts
            if item.relation == "located_at" and item.value != observation.node
        )
        if self.communication_enabled and observation.energy >= self.communication_cost:
            actions.extend(
                AgentAction("communicate", receiver_id, item)
                for receiver_id in observation.authorized_recipients
                for item in active_facts
            )
        return tuple(actions)

    def act(self, observation: WorldObservation, rng: random.Random) -> AgentAction:
        state = self.state_key(observation)
        available = self.available_actions(observation)
        state_prefix = f"{state}|"
        has_learned_values = any(
            f"{state_prefix}{self.action_key(action)}" in self.q_values for action in available
        )
        self.decision_count += 1
        if has_learned_values:
            self.learned_q_decision_count += 1
            if state not in self.learned_q_state_visits:
                self.learned_q_state_visits.add(state)
                if self._transaction_log is not None:
                    self._transaction_new_state_visits.append(state)
        if rng.random() < self.exploration_rate:
            selected = rng.choice(available)
        else:
            values = [
                self.q_values.get(f"{state}|{self.action_key(action)}", 0.0) for action in available
            ]
            best = max(values)
            selected = rng.choice(
                [action for action, value in zip(available, values, strict=True) if value == best]
            )
        return selected

    def export_learned_state(self) -> dict[str, Any]:
        """Return an isolated copy of learned Q values, excluding episode memory."""
        from copy import deepcopy

        return {"q_values": deepcopy(self.q_values), "experiences": deepcopy(self.experiences)}

    def load_learned_state(self, state: dict[str, Any]) -> None:
        """Install an isolated Q table and disable updates for evaluation."""
        from copy import deepcopy

        q_values = state.get("q_values")
        experiences = state.get("experiences")
        if not isinstance(q_values, dict) or not isinstance(experiences, list):
            raise ValueError("invalid learned policy state")
        self.q_values = deepcopy(q_values)
        self.experiences = []
        self.learning_enabled = False
        learned_states = {
            str(item["observation_state"])
            for item in experiences
            if isinstance(item, dict) and "observation_state" in item
        }
        self.learned_q_state_keys = {
            state_key
            for state_key in learned_states
            if any(key.startswith(f"{state_key}|") for key in self.q_values)
        }
        self.decision_count = 0
        self.learned_q_decision_count = 0
        self.learned_q_state_visits.clear()

    def learn(
        self,
        observation: WorldObservation,
        action: AgentAction,
        reward: float,
        next_observation: WorldObservation,
        step: int,
    ) -> None:
        if not self.learning_enabled:
            return
        current_key = self.state_key(observation)
        action_key = f"{current_key}|{self.action_key(action)}"
        next_actions = (
            self.available_actions(next_observation) if not next_observation.terminal else ()
        )
        future = max(
            (
                self.q_values.get(
                    f"{self.state_key(next_observation)}|{self.action_key(item)}", 0.0
                )
                for item in next_actions
            ),
            default=0.0,
        )
        old = self.q_values.get(action_key, 0.0)
        had_action_value = action_key in self.q_values
        evicted: tuple[str, float] | None = None
        if not had_action_value and len(self.q_values) >= self.max_q_entries:
            oldest_key = next(iter(self.q_values))
            evicted = (oldest_key, self.q_values[oldest_key])
        experience = {
            "step": step,
            "observation_state": current_key,
            "action": self.action_key(action),
            "reward": reward,
            "next_state": self.state_key(next_observation),
        }
        remove_count = max(0, len(self.experiences) + 1 - self.max_experiences)
        record = {
            "action_key": action_key,
            "had_action_value": had_action_value,
            "old_action_value": old,
            "evicted": evicted,
            "q_written": False,
            "experience": experience,
            "experience_added": False,
            "removed_experiences": tuple(self.experiences[:remove_count]),
        }
        if self._transaction_log is not None:
            self._transaction_log.append(record)
        if action_key not in self.q_values and len(self.q_values) >= self.max_q_entries:
            self.q_values.pop(next(iter(self.q_values)))
        self.q_values[action_key] = old + self.learning_rate * (
            reward + self.discount_factor * future - old
        )
        record["q_written"] = True
        self.experiences.append(experience)
        record["experience_added"] = True
        if len(self.experiences) > self.max_experiences:
            del self.experiences[: len(self.experiences) - self.max_experiences]

    def begin_transaction(self) -> None:
        """Enable a bounded undo journal for world-step learning updates."""
        if self._transaction_log is not None:
            raise RuntimeError("policy transaction is already active")
        self._transaction_log = []
        self._transaction_decision_count = self.decision_count
        self._transaction_learned_q_decision_count = self.learned_q_decision_count
        self._transaction_new_state_visits = []

    def commit_transaction(self) -> None:
        """Discard undo records after the containing world round commits."""
        self._transaction_log = None
        self._transaction_decision_count = None
        self._transaction_learned_q_decision_count = None
        self._transaction_new_state_visits = []

    def rollback_transaction(self) -> None:
        """Undo Q and experience changes made since begin_transaction."""
        if self._transaction_log is None:
            return
        for record in reversed(self._transaction_log):
            if record["q_written"]:
                if record["had_action_value"]:
                    self.q_values[record["action_key"]] = record["old_action_value"]
                else:
                    self.q_values.pop(record["action_key"], None)
            evicted = record["evicted"]
            if evicted is not None:
                restored = {evicted[0]: evicted[1]}
                restored.update(self.q_values)
                self.q_values.clear()
                self.q_values.update(restored)
            if record["experience_added"] and self.experiences:
                if self.experiences[-1] is record["experience"]:
                    self.experiences.pop()
                removed = record["removed_experiences"]
                if removed:
                    self.experiences[0:0] = removed
        if self._transaction_decision_count is not None:
            self.decision_count = self._transaction_decision_count
        if self._transaction_learned_q_decision_count is not None:
            self.learned_q_decision_count = self._transaction_learned_q_decision_count
        for state_key in reversed(self._transaction_new_state_visits):
            self.learned_q_state_visits.discard(state_key)
        self._transaction_log = None
        self._transaction_decision_count = None
        self._transaction_learned_q_decision_count = None
        self._transaction_new_state_visits = []

    def to_document(self) -> dict[str, Any]:
        return {
            "type": "tabular_q",
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "exploration_rate": self.exploration_rate,
            "movement_cost": self.movement_cost,
            "collection_cost": self.collection_cost,
            "communication_cost": self.communication_cost,
            "communication_enabled": self.communication_enabled,
            "max_q_entries": self.max_q_entries,
            "max_experiences": self.max_experiences,
            "learning_enabled": self.learning_enabled,
            "q_values": self.q_values,
            "q_value_entries": [[key, value] for key, value in self.q_values.items()],
            "experiences": self.experiences,
            "decision_count": self.decision_count,
            "learned_q_decision_count": self.learned_q_decision_count,
            "learned_q_state_visits": sorted(self.learned_q_state_visits),
            "learned_q_state_keys": sorted(self.learned_q_state_keys),
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> TabularQPolicy:
        if document.get("type") != "tabular_q":
            raise ValueError("unsupported individual policy snapshot type")
        raw_q_entries = document.get("q_value_entries")
        if raw_q_entries is None:
            q_values = {str(key): float(value) for key, value in document["q_values"].items()}
        else:
            if not isinstance(raw_q_entries, list) or any(
                not isinstance(item, list) or len(item) != 2 for item in raw_q_entries
            ):
                raise ValueError("snapshot contains malformed ordered Q entries")
            q_values = {str(item[0]): float(item[1]) for item in raw_q_entries}
            legacy_values = {str(key): float(value) for key, value in document["q_values"].items()}
            if len(q_values) != len(raw_q_entries) or q_values != legacy_values:
                raise ValueError("snapshot ordered Q entries do not match the Q table")
        if any(not math.isfinite(value) for value in q_values.values()):
            raise ValueError("snapshot contains non-finite policy values")
        policy = cls(
            float(document["learning_rate"]),
            float(document["discount_factor"]),
            float(document["exploration_rate"]),
            int(document.get("movement_cost", 1)),
            int(document.get("collection_cost", 2)),
            int(document.get("communication_cost", 1)),
            bool(document.get("communication_enabled", True)),
            int(document.get("max_q_entries", 16_384)),
            int(document.get("max_experiences", 4096)),
            bool(document.get("learning_enabled", True)),
            q_values,
            list(document["experiences"]),
        )
        policy.decision_count = int(document.get("decision_count", 0))
        policy.learned_q_decision_count = int(document.get("learned_q_decision_count", 0))
        policy.learned_q_state_visits = {
            str(item) for item in document.get("learned_q_state_visits", [])
        }
        policy.learned_q_state_keys = {
            str(item) for item in document.get("learned_q_state_keys", [])
        }
        if (
            policy.decision_count < 0
            or not 0 <= policy.learned_q_decision_count <= policy.decision_count
        ):
            raise ValueError("snapshot contains invalid decision instrumentation")
        if len(policy.learned_q_state_keys) > policy.max_q_entries:
            raise ValueError("snapshot contains invalid learned-state instrumentation")
        return policy
