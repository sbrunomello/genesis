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
    collection_cost: int = 2
    communication_cost: int = 1
    communication_enabled: bool = True
    q_values: dict[str, float] = field(default_factory=dict)
    experiences: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0.0 <= self.exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")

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
        actions = [AgentAction("move-left"), AgentAction("move-right"), AgentAction("wait")]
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
        if observation.energy <= 0:
            return AgentAction("wait")
        state = self.state_key(observation)
        available = self.available_actions(observation)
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

    def learn(
        self,
        observation: WorldObservation,
        action: AgentAction,
        reward: float,
        next_observation: WorldObservation,
        step: int,
    ) -> None:
        current_key = self.state_key(observation)
        action_key = f"{current_key}|{self.action_key(action)}"
        next_actions = (
            self.available_actions(next_observation)
            if next_observation.energy > 0
            else (AgentAction("wait"),)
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
        self.q_values[action_key] = old + self.learning_rate * (
            reward + self.discount_factor * future - old
        )
        self.experiences.append(
            {
                "step": step,
                "observation_state": current_key,
                "action": self.action_key(action),
                "reward": reward,
                "next_state": self.state_key(next_observation),
            }
        )

    def to_document(self) -> dict[str, Any]:
        return {
            "type": "tabular_q",
            "learning_rate": self.learning_rate,
            "discount_factor": self.discount_factor,
            "exploration_rate": self.exploration_rate,
            "collection_cost": self.collection_cost,
            "communication_cost": self.communication_cost,
            "communication_enabled": self.communication_enabled,
            "q_values": self.q_values,
            "experiences": self.experiences,
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> TabularQPolicy:
        if document.get("type") != "tabular_q":
            raise ValueError("unsupported individual policy snapshot type")
        q_values = {str(key): float(value) for key, value in document["q_values"].items()}
        if any(not math.isfinite(value) for value in q_values.values()):
            raise ValueError("snapshot contains non-finite policy values")
        return cls(
            float(document["learning_rate"]),
            float(document["discount_factor"]),
            float(document["exploration_rate"]),
            int(document.get("collection_cost", 2)),
            int(document.get("communication_cost", 1)),
            bool(document.get("communication_enabled", True)),
            q_values,
            list(document["experiences"]),
        )
