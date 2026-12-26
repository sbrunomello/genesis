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
        """Encode only local percepts; virtual map node names do not enter policy state."""
        visible = ",".join(
            f"{item.resource_id}:{item.units}" for item in observation.visible_resources
        )
        return f"resources={visible}|energy={min(observation.energy, 3)}"

    def available_actions(self, observation: WorldObservation) -> tuple[str, ...]:
        actions = ["move-left", "move-right", "wait"]
        if observation.visible_resources and observation.energy >= self.collection_cost:
            actions.append("collect")
        return tuple(actions)

    def act(self, observation: WorldObservation, rng: random.Random) -> AgentAction:
        if observation.energy <= 0:
            return AgentAction("wait")
        state = self.state_key(observation)
        available = self.available_actions(observation)
        if rng.random() < self.exploration_rate:
            selected = rng.choice(available)
        else:
            values = [self.q_values.get(f"{state}|{action}", 0.0) for action in available]
            best = max(values)
            selected = rng.choice(
                [action for action, value in zip(available, values, strict=True) if value == best]
            )
        target = (
            observation.visible_resources[0].resource_id if observation.visible_resources else None
        )
        return AgentAction(selected, target)

    def learn(
        self,
        observation: WorldObservation,
        action: AgentAction,
        reward: float,
        next_observation: WorldObservation,
        step: int,
    ) -> None:
        current_key = self.state_key(observation)
        action_key = f"{current_key}|{action.kind}"
        next_actions = (
            self.available_actions(next_observation) if next_observation.energy > 0 else ("wait",)
        )
        future = max(
            (
                self.q_values.get(f"{self.state_key(next_observation)}|{item}", 0.0)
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
                "action": action.kind,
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
            q_values,
            list(document["experiences"]),
        )
