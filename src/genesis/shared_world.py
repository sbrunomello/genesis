"""Small persistent graph world with local sensors and independent learned policies."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import uuid
from collections.abc import Callable
from copy import deepcopy
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from genesis.cognitive_core import IndividualMemory, Observation
from genesis.tabular_policy import IndividualPolicy, TabularQPolicy
from genesis.world_contracts import AgentAction, KnownFact, VisibleResource, WorldObservation

SNAPSHOT_VERSION = 5


@dataclass(frozen=True, slots=True)
class WorldConfig:
    """Explicit bounded world rules; resource state remains hidden from agent policies."""

    seed: int
    nodes: tuple[str, ...] = ("node-0", "node-1", "node-2", "node-3")
    agent_ids: tuple[str, ...] = ("agent-0", "agent-1", "agent-2", "agent-3")
    starting_nodes: tuple[str, ...] = ()
    resource_sites: tuple[tuple[str, str, int], ...] = (("resource-0", "node-1", 2),)
    max_steps: int = 100
    initial_energy: int = 20
    energy_capacity: int = 24
    movement_cost: int = 1
    collection_cost: int = 2
    communication_cost: int = 1
    resource_energy_gain: int = 6
    resource_regeneration_interval: int = 0
    resource_regeneration_units: int = 1
    knowledge_ttl_steps: int = 12
    max_memory_episodes: int = 4096
    max_memory_facts: int = 1024
    max_contradictions_per_fact: int = 16
    max_policy_experiences: int = 4096
    max_q_entries: int = 16_384
    max_inventory_units_per_resource: int = 1000
    max_event_records: int = 2_000_000
    max_message_bytes: int = 512
    communication_mode: str = "autonomous"
    communication_enabled: bool | None = None
    message_content_intervention: str = "truthful"
    authorized_communication_pairs: tuple[tuple[str, str], ...] = ()
    conflict_resolution: str = "stable_id"
    learning_rate: float = 0.25
    discount_factor: float = 0.9
    exploration_rate: float = 0.15

    def __post_init__(self) -> None:
        if self.communication_enabled is not None:
            object.__setattr__(
                self,
                "communication_mode",
                "autonomous" if self.communication_enabled else "disabled",
            )
        if self.communication_mode not in {"disabled", "autonomous", "controlled"}:
            raise ValueError("communication_mode must be disabled, autonomous, or controlled")
        if self.seed < 0 or not 3 <= len(self.nodes) <= 64:
            raise ValueError("seed must be non-negative and nodes must contain 3..64 entries")
        if len(set(self.nodes)) != len(self.nodes) or any(not item.strip() for item in self.nodes):
            raise ValueError("node identifiers must be non-empty and unique")
        if not 2 <= len(self.agent_ids) <= 8 or len(set(self.agent_ids)) != len(self.agent_ids):
            raise ValueError("agent identifiers must be unique and population must contain 2..8")
        if any(not item.strip() for item in self.agent_ids):
            raise ValueError("agent identifiers must be non-empty")
        if self.starting_nodes and (
            len(self.starting_nodes) != len(self.agent_ids)
            or any(node not in self.nodes for node in self.starting_nodes)
        ):
            raise ValueError("starting_nodes must map every agent to a configured node")
        if not 1 <= len(self.resource_sites) <= 64:
            raise ValueError("world must contain 1..64 resources")
        resource_ids: set[str] = set()
        for resource_id, location, units in self.resource_sites:
            if not resource_id.strip() or resource_id in resource_ids:
                raise ValueError("resource identifiers must be non-empty and unique")
            if location not in self.nodes or not 1 <= units <= 1000:
                raise ValueError("resource location must be a node and units must be in 1..1000")
            resource_ids.add(resource_id)
        if not 1 <= self.max_steps <= 100_000:
            raise ValueError("max_steps must be in 1..100000")
        if (
            self.energy_capacity < 1
            or not 1 <= self.initial_energy <= self.energy_capacity
            or min(self.movement_cost, self.collection_cost, self.communication_cost) < 0
            or max(self.movement_cost, self.collection_cost, self.communication_cost)
            > self.energy_capacity
        ):
            raise ValueError("energy capacity, initial energy, and action costs are inconsistent")
        if not 1 <= self.resource_energy_gain <= self.energy_capacity:
            raise ValueError("resource_energy_gain must be in 1..energy_capacity")
        if (
            self.resource_regeneration_interval < 0
            or not 1 <= self.resource_regeneration_units <= 1000
        ):
            raise ValueError("resource regeneration settings are invalid")
        if (
            not 1 <= self.knowledge_ttl_steps <= 100_000
            or min(
                self.max_memory_episodes,
                self.max_memory_facts,
                self.max_contradictions_per_fact,
                self.max_policy_experiences,
                self.max_q_entries,
                self.max_inventory_units_per_resource,
                self.max_event_records,
            )
            < 1
        ):
            raise ValueError("knowledge validity and memory bounds are invalid")
        if not 16 <= self.max_message_bytes <= 4096:
            raise ValueError("max_message_bytes must be in 16..4096")
        if self.message_content_intervention not in {
            "truthful",
            "randomized",
            "deliberately_wrong",
        }:
            raise ValueError("unsupported message content intervention")
        if self.conflict_resolution not in {"stable_id", "seeded_random"}:
            raise ValueError("unsupported conflict resolution")
        allowed = set(self.agent_ids)
        pairs = set(self.authorized_communication_pairs)
        if (
            any(len(pair) != 2 for pair in self.authorized_communication_pairs)
            or len(pairs) != len(self.authorized_communication_pairs)
            or any(
                sender not in allowed or receiver not in allowed or sender == receiver
                for sender, receiver in pairs
            )
        ):
            raise ValueError(
                "authorized communication pairs must contain distinct configured agents"
            )
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0.0 <= self.exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")


@dataclass(slots=True)
class WorldAgent:
    agent_id: str
    node: str
    energy: int
    memory: IndividualMemory
    policy: IndividualPolicy
    inventory: dict[str, int] = field(default_factory=dict)

    @property
    def q_values(self) -> dict[str, float]:
        return self.policy.q_values if isinstance(self.policy, TabularQPolicy) else {}

    @property
    def experiences(self) -> list[dict[str, Any]]:
        return self.policy.experiences if isinstance(self.policy, TabularQPolicy) else []


class SharedWorld:
    """Deterministic, resumable ring world with owner-scoped Q-learning agents."""

    def __init__(
        self,
        config: WorldConfig,
        run_id: str | None = None,
        policy_factory: Callable[[str, WorldConfig], IndividualPolicy] | None = None,
    ) -> None:
        self.config = config
        self.run_id = (
            run_id or f"world-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        )
        self.rng_stream_seeds = {
            stream: _derive_seed(config.seed, stream)
            for stream in ("environment", "intervention", "communication", "conflict")
        }
        self.environment_rng = random.Random(self.rng_stream_seeds["environment"])
        self.intervention_rng = random.Random(self.rng_stream_seeds["intervention"])
        self.communication_rng = random.Random(self.rng_stream_seeds["communication"])
        self.conflict_rng = random.Random(self.rng_stream_seeds["conflict"])
        self.policy_rng_seeds = {
            agent_id: _derive_seed(config.seed, f"policy:{agent_id}")
            for agent_id in config.agent_ids
        }
        self.policy_rngs = {
            agent_id: random.Random(seed) for agent_id, seed in self.policy_rng_seeds.items()
        }
        self.rng = random.Random(config.seed)  # retained for v2 checkpoint inspection
        self.step_index = 0
        self.resource_state: dict[str, dict[str, str | int]] = {
            resource_id: {"node": node, "units": units}
            for resource_id, node, units in config.resource_sites
        }
        self.agents = {
            agent_id: WorldAgent(
                agent_id,
                config.starting_nodes[index]
                if config.starting_nodes
                else config.nodes[index % len(config.nodes)],
                config.initial_energy,
                IndividualMemory(
                    agent_id,
                    max_episodes=config.max_memory_episodes,
                    max_semantic_facts=config.max_memory_facts,
                    max_contradictions_per_fact=config.max_contradictions_per_fact,
                ),
                (policy_factory or _default_policy)(agent_id, config),
            )
            for index, agent_id in enumerate(config.agent_ids)
        }
        self.events: list[dict[str, Any]] = []
        self._pending_messages: list[dict[str, Any]] = []
        self._pending_transitions: dict[str, tuple[WorldObservation, AgentAction, float]] = {}

    def sensor_view(self, agent_id: str) -> WorldObservation:
        """Return only the selected agent's local sensor reading."""
        agent = self.agents[agent_id]
        index = self.config.nodes.index(agent.node)
        neighbors = (
            self.config.nodes[(index - 1) % len(self.config.nodes)],
            self.config.nodes[(index + 1) % len(self.config.nodes)],
        )
        visible = tuple(
            VisibleResource(resource_id, int(item["units"]))
            for resource_id, item in sorted(self.resource_state.items())
            if item["node"] == agent.node
        )
        known_facts = tuple(
            KnownFact(item, active)
            for item, active in agent.memory.current_entries(self.step_index)
        )
        authorized_recipients = tuple(
            other_id
            for other_id in self.config.agent_ids
            if self.config.communication_mode == "autonomous"
            and other_id != agent_id
            and self._communication_authorized(agent_id, other_id)
        )
        return WorldObservation(
            agent_id,
            self.step_index,
            agent.node,
            neighbors,
            agent.energy,
            visible,
            tuple(
                VisibleResource(resource_id, units)
                for resource_id, units in sorted(agent.inventory.items())
                if units > 0
            ),
            known_facts,
            authorized_recipients,
            self.config.energy_capacity,
        )

    def _communication_authorized(self, sender_id: str, receiver_id: str) -> bool:
        if self.config.authorized_communication_pairs:
            return (sender_id, receiver_id) in self.config.authorized_communication_pairs
        return sender_id != receiver_id

    def step(
        self,
        actions: dict[str, AgentAction] | None = None,
        *,
        controlled_communication: bool = False,
    ) -> list[dict[str, Any]]:
        """Run a round transaction and restore all mutable state on infrastructure errors."""
        if self.step_index >= self.config.max_steps:
            raise RuntimeError("world reached configured max_steps")
        event_bound = (
            len(self.agents) * (len(self.resource_state) + 5) + 2 * len(self.resource_state) + 4
        )
        if len(self.events) + event_bound > self.config.max_event_records:
            raise RuntimeError("configured world event retention limit would be exceeded")
        if actions is not None:
            self._validate_action_map(actions, controlled_communication, preflight=True)
        checkpoint = self._capture_round_state()
        try:
            for agent in self.agents.values():
                agent.memory.begin_transaction()
                if type(agent.policy) is TabularQPolicy:
                    agent.policy.begin_transaction()
            result = self._step_once(actions, controlled_communication=controlled_communication)
            for agent in self.agents.values():
                agent.memory.commit_transaction()
                if type(agent.policy) is TabularQPolicy:
                    agent.policy.commit_transaction()
            return result
        except Exception:
            self._restore_round_state(checkpoint)
            raise

    def _capture_round_state(self) -> dict[str, Any]:
        """Capture bounded mutable state without copying the append-only event history."""
        agents: dict[str, dict[str, Any]] = {}
        for agent_id, agent in self.agents.items():
            policy_state: tuple[str, Any] = (
                ("tabular", None)
                if type(agent.policy) is TabularQPolicy
                else ("copy", deepcopy(agent.policy))
            )
            agents[agent_id] = {
                "node": agent.node,
                "energy": agent.energy,
                "inventory": agent.inventory.copy(),
                "policy": policy_state,
            }
        rngs = {
            "communication": self.communication_rng.getstate(),
            "policies": {agent_id: rng.getstate() for agent_id, rng in self.policy_rngs.items()},
        }
        return {
            "step_index": self.step_index,
            "resource_state": {key: value.copy() for key, value in self.resource_state.items()},
            "agents": agents,
            "pending_messages": deepcopy(self._pending_messages),
            "pending_transitions": self._pending_transitions.copy(),
            "events_length": len(self.events),
            "rngs": rngs,
        }

    @staticmethod
    def _restore_policy(policy: IndividualPolicy, saved: IndividualPolicy) -> IndividualPolicy:
        """Restore a policy in place when possible, preserving references held by callers."""
        if is_dataclass(policy):
            try:
                for item in fields(policy):
                    setattr(policy, item.name, deepcopy(getattr(saved, item.name)))
            except AttributeError:
                return saved
            return policy
        if hasattr(policy, "__dict__") and hasattr(saved, "__dict__"):
            vars(policy).clear()
            vars(policy).update(deepcopy(vars(saved)))
            return policy
        slot_names = {
            name
            for owner in type(policy).__mro__
            for name in (
                owner.__dict__.get("__slots__", ())
                if isinstance(owner.__dict__.get("__slots__", ()), tuple)
                else (owner.__dict__.get("__slots__"),)
            )
            if isinstance(name, str) and name not in {"__dict__", "__weakref__"}
        }
        if slot_names:
            for name in slot_names:
                setattr(policy, name, deepcopy(getattr(saved, name)))
            return policy
        return saved

    def _restore_round_state(self, checkpoint: dict[str, Any]) -> None:
        self.step_index = checkpoint["step_index"]
        self.resource_state = checkpoint["resource_state"]
        for agent_id, saved in checkpoint["agents"].items():
            agent = self.agents[agent_id]
            agent.node = saved["node"]
            agent.energy = saved["energy"]
            agent.inventory = saved["inventory"]
            agent.memory.rollback_transaction()
            policy_kind, policy_state = saved["policy"]
            if policy_kind == "tabular" and type(agent.policy) is TabularQPolicy:
                agent.policy.rollback_transaction()
            else:
                agent.policy = self._restore_policy(agent.policy, policy_state)
        self._pending_messages = checkpoint["pending_messages"]
        self._pending_transitions = checkpoint["pending_transitions"]
        del self.events[checkpoint["events_length"] :]
        rngs = checkpoint["rngs"]
        self.communication_rng.setstate(rngs["communication"])
        for agent_id, state in rngs["policies"].items():
            self.policy_rngs[agent_id].setstate(state)

    def _step_once(
        self,
        actions: dict[str, AgentAction] | None = None,
        *,
        controlled_communication: bool = False,
    ) -> list[dict[str, Any]]:
        """Run one atomic round; learn against the next decision-time observation."""
        if self.step_index >= self.config.max_steps:
            raise RuntimeError("world reached configured max_steps")
        event_bound = (
            len(self.agents) * (len(self.resource_state) + 5) + 2 * len(self.resource_state) + 4
        )
        if len(self.events) + event_bound > self.config.max_event_records:
            raise RuntimeError("configured world event retention limit would be exceeded")
        if actions is not None:
            self._validate_action_map(actions, controlled_communication, preflight=True)
        start = len(self.events)
        observations = self._prepare_decision_state()
        if self._pending_transitions:
            for agent_id, (
                previous,
                prior_action,
                prior_reward,
            ) in self._pending_transitions.items():
                policy = self.agents[agent_id].policy
                before_q_entries = len(self.agents[agent_id].q_values)
                before_experiences = len(self.agents[agent_id].experiences)
                policy.learn(
                    previous, prior_action, prior_reward, observations[agent_id], self.step_index
                )
                if isinstance(policy, TabularQPolicy) and policy.learning_enabled:
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "learning_update",
                            "agent": agent_id,
                            "q_entries": len(policy.q_values),
                            "experience_count": len(policy.experiences),
                            "q_entries_before": before_q_entries,
                            "experience_count_before": before_experiences,
                        }
                    )
            self._pending_transitions.clear()
        chosen = {
            agent_id: (
                actions[agent_id]
                if actions is not None and agent_id in actions
                else agent.policy.act(observations[agent_id], self.policy_rngs[agent_id])
            )
            for agent_id, agent in self.agents.items()
        }
        self._validate_action_map(chosen, controlled_communication, preflight=False)
        reward = {agent_id: -0.01 for agent_id in self.agents}
        resource_delta: dict[str, int] = {}
        transition_actions: dict[str, AgentAction] = {}
        for agent_id in sorted(chosen):
            action = chosen[agent_id]
            agent = self.agents[agent_id]
            observation = observations[agent_id]
            event: dict[str, Any] = {
                "step": self.step_index,
                "type": "action",
                "agent": agent_id,
                "action": action.kind,
                "node": agent.node,
                "energy": agent.energy,
                "success": False,
                "failure_reason": None,
            }
            canonical_fact = (
                self._canonical_fact(agent_id, action.observation)
                if action.observation is not None
                else None
            )
            if action.kind in {"move-left", "move-right", "navigate"}:
                if agent.energy < self.config.movement_cost:
                    event["failure_reason"] = "insufficient_energy"
                else:
                    if action.kind == "move-left":
                        delta = -1
                    elif action.kind == "move-right":
                        delta = 1
                    else:
                        assert canonical_fact is not None
                        target_index = self.config.nodes.index(canonical_fact.value)
                        right = (target_index - self.config.nodes.index(agent.node)) % len(
                            self.config.nodes
                        )
                        delta = 1 if right <= len(self.config.nodes) // 2 else -1
                    current = self.config.nodes.index(agent.node)
                    agent.node = self.config.nodes[(current + delta) % len(self.config.nodes)]
                    agent.energy -= self.config.movement_cost
                    event.update(
                        node=agent.node,
                        energy=agent.energy,
                        success=True,
                        virtual_cost=self.config.movement_cost,
                    )
                    if action.kind == "navigate" and canonical_fact is not None:
                        event.update(
                            knowledge_source=canonical_fact.source,
                            knowledge_sender=canonical_fact.source_agent,
                            knowledge_observed_step=canonical_fact.observed_step,
                            knowledge_received_step=canonical_fact.received_step,
                            knowledge_valid_until_step=canonical_fact.valid_until_step,
                            knowledge_provenance=list(canonical_fact.provenance),
                        )
            elif action.kind == "collect":
                assert action.target is not None
                target = self.resource_state[action.target]
                local = any(
                    item.resource_id == action.target for item in observation.visible_resources
                )
                if agent.energy < self.config.collection_cost:
                    event["failure_reason"] = "insufficient_energy"
                elif not local or int(target["units"]) - resource_delta.get(action.target, 0) <= 0:
                    event["failure_reason"] = "resource_unavailable"
                elif (
                    agent.inventory.get(action.target, 0)
                    >= self.config.max_inventory_units_per_resource
                ):
                    event["failure_reason"] = "inventory_capacity"
                else:
                    resource_delta[action.target] = resource_delta.get(action.target, 0) + 1
                    agent.energy -= self.config.collection_cost
                    agent.inventory[action.target] = agent.inventory.get(action.target, 0) + 1
                    reward[agent_id] = 1.0
                    event.update(
                        success=True,
                        resource=action.target,
                        energy=agent.energy,
                        virtual_cost=self.config.collection_cost,
                    )
            elif action.kind == "use":
                assert action.target is not None
                amount = agent.inventory.get(action.target, 0)
                if amount <= 0:
                    event["failure_reason"] = "inventory_empty"
                elif agent.energy >= self.config.energy_capacity:
                    event["failure_reason"] = "energy_full"
                else:
                    agent.inventory[action.target] = amount - 1
                    agent.energy = min(
                        self.config.energy_capacity, agent.energy + self.config.resource_energy_gain
                    )
                    reward[agent_id] = 0.5
                    event.update(
                        success=True,
                        resource=action.target,
                        energy=agent.energy,
                        virtual_cost=0,
                        resource_energy_gain=self.config.resource_energy_gain,
                    )
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "resource_used",
                            "agent": agent_id,
                            "resource": action.target,
                            "units": 1,
                            "energy_gained": self.config.resource_energy_gain,
                        }
                    )
            elif action.kind == "communicate":
                assert action.target is not None and canonical_fact is not None
                if agent.energy < self.config.communication_cost:
                    event["failure_reason"] = "insufficient_energy"
                else:
                    outgoing = self._intervene_on_payload(canonical_fact)
                    encoded = _json_compatible(asdict(outgoing))
                    payload_bytes = len(json.dumps(encoded, sort_keys=True).encode("utf-8"))
                    if payload_bytes > self.config.max_message_bytes:
                        event["failure_reason"] = "payload_too_large_after_intervention"
                    else:
                        agent.energy -= self.config.communication_cost
                        self._pending_messages.append(
                            {"sender": agent_id, "receiver": action.target, "observation": encoded}
                        )
                        mode = (
                            "controlled_intervention" if controlled_communication else "autonomous"
                        )
                        self.events.append(
                            {
                                "step": self.step_index,
                                "type": "message_sent",
                                "sender": agent_id,
                                "receiver": action.target,
                                "payload": encoded,
                                "payload_bytes": payload_bytes,
                                "virtual_cost": self.config.communication_cost,
                                "communication_mode": mode,
                            }
                        )
                        event.update(
                            success=True,
                            receiver=action.target,
                            payload=encoded,
                            energy=agent.energy,
                            communication_mode=mode,
                        )
            else:
                event["success"] = True
            transition_actions[agent_id] = action
            self.events.append(event)
        for item in self.events[start:]:
            if (
                item.get("type") == "action"
                and item.get("action") == "collect"
                and item.get("success") is True
            ):
                self.events.append(
                    {
                        "step": self.step_index,
                        "type": "resource_collected",
                        "agent": item["agent"],
                        "resource": item["resource"],
                        "units": 1,
                        "remaining": int(self.resource_state[item["resource"]]["units"])
                        - resource_delta[item["resource"]],
                    }
                )
        for resource_id, collected in resource_delta.items():
            self.resource_state[resource_id]["units"] = max(
                0, int(self.resource_state[resource_id]["units"]) - collected
            )
        for resource_id, collected in resource_delta.items():
            self.events.append(
                {
                    "step": self.step_index,
                    "type": "resource_collection_batch",
                    "resource": resource_id,
                    "units": collected,
                    "remaining": int(self.resource_state[resource_id]["units"]),
                }
            )
        self._pending_transitions = {
            agent_id: (observations[agent_id], transition_actions[agent_id], reward[agent_id])
            for agent_id in self.agents
        }
        self.step_index += 1
        if self.step_index == self.config.max_steps:
            terminal = {
                agent_id: replace(self.sensor_view(agent_id), step=self.step_index, terminal=True)
                for agent_id in self.agents
            }
            for agent_id, (
                previous,
                prior_action,
                prior_reward,
            ) in self._pending_transitions.items():
                policy = self.agents[agent_id].policy
                before_q_entries = len(self.agents[agent_id].q_values)
                before_experiences = len(self.agents[agent_id].experiences)
                policy.learn(
                    previous, prior_action, prior_reward, terminal[agent_id], self.step_index
                )
                if isinstance(policy, TabularQPolicy) and policy.learning_enabled:
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "learning_update",
                            "agent": agent_id,
                            "q_entries": len(policy.q_values),
                            "experience_count": len(policy.experiences),
                            "q_entries_before": before_q_entries,
                            "experience_count_before": before_experiences,
                            "terminal": True,
                        }
                    )
            self._pending_transitions.clear()
        return self.events[start:]

    def _prepare_decision_state(self) -> dict[str, WorldObservation]:
        if (
            self.config.resource_regeneration_interval > 0
            and self.step_index > 0
            and self.step_index % self.config.resource_regeneration_interval == 0
        ):
            for resource_id, state in self.resource_state.items():
                previous = int(state["units"])
                current = min(1000, previous + self.config.resource_regeneration_units)
                state["units"] = current
                if current > previous:
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "resource_regenerated",
                            "resource": resource_id,
                            "units": current - previous,
                            "capacity_added": current - previous,
                            "remaining": current,
                        }
                    )
        for message in self._pending_messages:
            receiver_id = str(message["receiver"])
            sender_id = str(message["sender"])
            fact_data = message["observation"]
            fact = Observation(**fact_data)
            expired = fact.valid_until_step is not None and self.step_index > fact.valid_until_step
            if not expired:
                self.agents[receiver_id].memory.receive(fact, sender_id, self.step_index)
            else:
                self.agents[receiver_id].memory.observe(
                    replace(
                        fact, received_step=self.step_index, source_agent=sender_id, direct=False
                    ),
                    at_step=self.step_index,
                )
            self.events.append(
                {
                    "step": self.step_index,
                    "type": "message_received",
                    "sender": sender_id,
                    "receiver": receiver_id,
                    "payload": fact_data,
                    "valid": not expired,
                    "invalid_reason": "expired" if expired else None,
                }
            )
        self._pending_messages.clear()
        for agent_id, agent in self.agents.items():
            for resource_id, state in sorted(self.resource_state.items()):
                if state["node"] != agent.node or int(state["units"]) <= 0:
                    continue
                observed_facts: list[Observation] = []
                for relation, value in (("located_at", agent.node), ("units", str(state["units"]))):
                    fact = Observation(
                        "sensor:local",
                        resource_id,
                        relation,
                        value,
                        observed_step=self.step_index,
                        received_step=self.step_index,
                        observer_id=agent_id,
                        direct=True,
                        provenance=(agent_id,),
                        valid_until_step=self.step_index + self.config.knowledge_ttl_steps,
                    )
                    agent.memory.observe(fact, at_step=self.step_index)
                    observed_facts.append(fact)
                self.events.append(
                    {
                        "step": self.step_index,
                        "type": "observation",
                        "agent": agent_id,
                        "node": agent.node,
                        "resource": resource_id,
                        "units": int(state["units"]),
                        "payload": _json_compatible([asdict(item) for item in observed_facts]),
                    }
                )
        return {agent_id: self.sensor_view(agent_id) for agent_id in self.agents}

    def _canonical_fact(self, agent_id: str, requested: Observation | None) -> Observation | None:
        if requested is None:
            return None
        candidates = [
            fact
            for fact, active in self.agents[agent_id].memory.current_entries(self.step_index)
            if active
            and (fact.subject, fact.relation, fact.value)
            == (requested.subject, requested.relation, requested.value)
        ]
        return candidates[0] if candidates else None

    def _validate_action_map(
        self,
        actions: dict[str, AgentAction],
        controlled_communication: bool,
        *,
        preflight: bool,
    ) -> None:
        if set(actions) - self.agents.keys():
            raise ValueError("actions contain an unknown agent identifier")
        for agent_id, action in actions.items():
            if not isinstance(action, AgentAction):
                raise ValueError("actions must contain AgentAction values")
            if action.kind not in {
                "move-left",
                "move-right",
                "navigate",
                "collect",
                "use",
                "wait",
                "communicate",
            }:
                raise ValueError(f"unsupported action: {action.kind}")
            if action.kind in {"move-left", "move-right", "wait"}:
                if action.target is not None or action.observation is not None:
                    raise ValueError(f"{action.kind} does not accept a target or observation")
            elif action.kind in {"navigate", "communicate"}:
                if action.target is None or action.observation is None:
                    raise ValueError(f"{action.kind} requires a target and evidence reference")
                if action.kind == "navigate":
                    canonical = self._canonical_fact(agent_id, action.observation)
                    if canonical is None or canonical.relation != "located_at":
                        raise ValueError("navigate requires active owner-scoped location evidence")
                    if canonical.value not in self.config.nodes:
                        raise ValueError("navigation evidence refers to an unknown node")
                    if action.target != canonical.value:
                        raise ValueError("navigation target must match the referenced evidence")
                else:
                    if action.target not in self.agents or action.target == agent_id:
                        raise ValueError("communication target must be another configured agent")
                    if not self._communication_authorized(agent_id, action.target):
                        raise ValueError("communication target is not authorized")
                    if self.config.communication_mode == "disabled":
                        raise ValueError("communication is disabled by the environment")
                    if (
                        self.config.communication_mode == "controlled"
                        and not controlled_communication
                    ):
                        raise ValueError("controlled communication requires explicit intervention")
                    if self.config.communication_mode == "autonomous" and controlled_communication:
                        raise ValueError(
                            "controlled intervention requires controlled communication mode"
                        )
                    if self._canonical_fact(agent_id, action.observation) is None:
                        raise ValueError("communication requires active owner-scoped evidence")
                    payload_bytes = len(
                        json.dumps(asdict(action.observation), sort_keys=True).encode("utf-8")
                    )
                    if payload_bytes > self.config.max_message_bytes:
                        raise ValueError("communication payload exceeds configured size limit")
            else:
                if action.target is None or action.target not in self.resource_state:
                    raise ValueError(f"{action.kind} requires a configured resource target")
                if action.observation is not None:
                    raise ValueError(f"{action.kind} does not accept an evidence reference")
        if preflight:
            return

    def _intervene_on_payload(self, fact: Observation) -> Observation:
        if self.config.message_content_intervention == "truthful" or fact.relation != "located_at":
            return fact
        choices = list(self.config.nodes)
        if self.config.message_content_intervention == "deliberately_wrong":
            choices = [node for node in choices if node != fact.value]
        return replace(
            fact,
            source="intervention:" + self.config.message_content_intervention,
            value=self.communication_rng.choice(choices),
            direct=False,
        )

    def relocate_resource(self, resource_id: str, node: str, units: int | None = None) -> None:
        """Apply an explicit environmental intervention and record its consequence."""
        if len(self.events) >= self.config.max_event_records:
            raise RuntimeError("configured world event retention limit would be exceeded")
        if resource_id not in self.resource_state or node not in self.config.nodes:
            raise ValueError("relocation requires a configured resource and world node")
        old_node = str(self.resource_state[resource_id]["node"])
        if node == old_node:
            raise ValueError("resource relocation must change the resource node")
        current_units = int(self.resource_state[resource_id]["units"])
        new_units = current_units if units is None else units
        if not 1 <= new_units <= 1000:
            raise ValueError("relocated resource units must be in 1..1000")
        self.resource_state[resource_id] = {"node": node, "units": new_units}
        self.events.append(
            {
                "step": self.step_index,
                "type": "environment_changed",
                "resource": resource_id,
                "previous_node": old_node,
                "previous_units": current_units,
                "node": node,
                "units": new_units,
                "capacity_added": new_units,
                "discarded_units": current_units,
            }
        )

    def to_document(self) -> dict[str, Any]:
        return {
            "format_version": SNAPSHOT_VERSION,
            "run_id": self.run_id,
            "config": asdict(self.config),
            "step_index": self.step_index,
            "resource_state": self.resource_state,
            "resource_order": list(self.resource_state),
            "initial_agent_nodes": {
                agent_id: (
                    self.config.starting_nodes[index]
                    if self.config.starting_nodes
                    else self.config.nodes[index % len(self.config.nodes)]
                )
                for index, agent_id in enumerate(self.config.agent_ids)
            },
            "agents": {
                agent_id: {
                    "node": agent.node,
                    "energy": agent.energy,
                    "inventory": agent.inventory,
                    "inventory_order": list(agent.inventory),
                    "memory": agent.memory.to_document(),
                    "policy": agent.policy.to_document(),
                }
                for agent_id, agent in self.agents.items()
            },
            "agent_order": list(self.agents),
            "events": self.events,
            "pending_messages": _json_compatible(self._pending_messages),
            "pending_transitions": {
                agent_id: {
                    "observation": _observation_state_document(observation),
                    "action": _action_document(action),
                    "reward": reward,
                }
                for agent_id, (observation, action, reward) in self._pending_transitions.items()
            },
            "pending_transition_order": list(self._pending_transitions),
            "rng_states": {
                "environment": self.environment_rng.getstate(),
                "intervention": self.intervention_rng.getstate(),
                "communication": self.communication_rng.getstate(),
                "conflict": self.conflict_rng.getstate(),
                "policies": {key: rng.getstate() for key, rng in self.policy_rngs.items()},
                "policy_order": list(self.policy_rngs),
            },
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> SharedWorld:
        snapshot_version = document.get("format_version")
        if snapshot_version not in {2, 3, 4, SNAPSHOT_VERSION}:
            raise ValueError("unsupported shared-world snapshot version")
        if snapshot_version == SNAPSHOT_VERSION:
            if any(
                key not in document
                for key in (
                    "resource_order",
                    "agent_order",
                    "pending_transition_order",
                )
            ):
                raise ValueError("version-5 snapshot is missing explicit world order metadata")
            rng_document = document.get("rng_states")
            if not isinstance(rng_document, dict) or "policy_order" not in rng_document:
                raise ValueError("version-5 snapshot is missing policy RNG order metadata")
            for agent_document in document.get("agents", {}).values():
                if (
                    "inventory_order" not in agent_document
                    or "q_value_entries" not in agent_document.get("policy", {})
                    or "contradiction_order" not in agent_document.get("memory", {})
                    or not isinstance(agent_document.get("memory", {}).get("semantic"), list)
                ):
                    raise ValueError("version-5 agent snapshot is missing order metadata")
        raw = dict(document["config"])
        if "communication_mode" not in raw:
            old_enabled = raw.pop("communication_enabled", True)
            raw["communication_mode"] = "autonomous" if old_enabled else "disabled"
        raw.pop("communication_enabled", None)
        raw.pop("information_transfer_reward", None)
        raw["nodes"] = tuple(raw["nodes"])
        raw["agent_ids"] = tuple(raw["agent_ids"])
        raw["starting_nodes"] = tuple(raw.get("starting_nodes", ()))
        raw["resource_sites"] = tuple(tuple(item) for item in raw["resource_sites"])
        raw["authorized_communication_pairs"] = tuple(
            tuple(item) for item in raw.get("authorized_communication_pairs", ())
        )
        config = WorldConfig(**raw)
        world = cls(config, str(document["run_id"]))
        if set(document["agents"]) != set(config.agent_ids):
            raise ValueError("snapshot agent identities do not match configuration")
        world.step_index = int(document["step_index"])
        if not 0 <= world.step_index <= config.max_steps:
            raise ValueError("snapshot step is outside configured limits")
        raw_resources = document["resource_state"]
        resource_order = _ordered_mapping_keys(
            document.get("resource_order"), raw_resources, "resource"
        )
        world.resource_state = {
            str(key): {
                "node": str(raw_resources[key]["node"]),
                "units": int(raw_resources[key]["units"]),
            }
            for key in resource_order
        }
        if set(world.resource_state) != {item[0] for item in config.resource_sites}:
            raise ValueError("snapshot resources do not match configuration")
        for resource in world.resource_state.values():
            if str(resource["node"]) not in config.nodes or not 0 <= int(resource["units"]) <= 1000:
                raise ValueError("snapshot contains invalid resource state")
        agent_order = _ordered_mapping_keys(
            document.get("agent_order"), document["agents"], "agent"
        )
        world.agents.clear()
        for agent_id in agent_order:
            raw_agent = document["agents"][agent_id]
            node = str(raw_agent["node"])
            energy = int(raw_agent["energy"])
            if node not in config.nodes or not 0 <= energy <= config.energy_capacity:
                raise ValueError("snapshot contains invalid agent body state")
            if "memory" in raw_agent:
                memory = IndividualMemory.from_document(raw_agent["memory"])
                if memory.owner_id != str(agent_id):
                    raise ValueError("snapshot contains cross-owner memory")
                if (
                    memory.max_episodes != config.max_memory_episodes
                    or memory.max_semantic_facts != config.max_memory_facts
                    or memory.max_contradictions_per_fact != config.max_contradictions_per_fact
                ):
                    raise ValueError("snapshot memory retention limits do not match configuration")
            else:
                memory = IndividualMemory(
                    str(agent_id),
                    max_episodes=config.max_memory_episodes,
                    max_semantic_facts=config.max_memory_facts,
                    max_contradictions_per_fact=config.max_contradictions_per_fact,
                )
                for item in raw_agent.get("memory_episodes", []):
                    memory.observe(Observation(**item))
            raw_inventory = raw_agent.get("inventory", {})
            inventory_order = _ordered_mapping_keys(
                raw_agent.get("inventory_order"), raw_inventory, "inventory"
            )
            inventory = {str(key): int(raw_inventory[key]) for key in inventory_order}
            if any(
                key not in world.resource_state or value < 0 for key, value in inventory.items()
            ):
                raise ValueError("snapshot contains invalid agent inventory")
            policy_document = dict(raw_agent["policy"])
            policy_document.setdefault("movement_cost", config.movement_cost)
            policy_document.setdefault("collection_cost", config.collection_cost)
            policy_document.setdefault("communication_cost", config.communication_cost)
            policy_document.setdefault(
                "communication_enabled", config.communication_mode == "autonomous"
            )
            policy_document.setdefault("max_q_entries", config.max_q_entries)
            policy_document.setdefault("max_experiences", config.max_policy_experiences)
            policy = TabularQPolicy.from_document(policy_document)
            if (
                policy.max_q_entries != config.max_q_entries
                or policy.max_experiences != config.max_policy_experiences
            ):
                raise ValueError("snapshot policy retention limits do not match configuration")
            world.agents[str(agent_id)] = WorldAgent(
                str(agent_id),
                node,
                energy,
                memory,
                policy,
                inventory,
            )
        world.events = list(document["events"])
        world._pending_messages = list(document["pending_messages"])
        raw_transitions = document.get("pending_transitions", {})
        transition_order = _ordered_mapping_keys(
            document.get("pending_transition_order"), raw_transitions, "pending transition"
        )
        world._pending_transitions = {
            str(agent_id): (
                _observation_state_from_document(raw_transitions[agent_id]["observation"]),
                _action_from_document(raw_transitions[agent_id]["action"]),
                float(raw_transitions[agent_id]["reward"]),
            )
            for agent_id in transition_order
        }
        if "rng_states" in document:
            states = document["rng_states"]
            world.environment_rng.setstate(_nested_tuple(states["environment"]))
            world.intervention_rng.setstate(_nested_tuple(states["intervention"]))
            world.communication_rng.setstate(_nested_tuple(states["communication"]))
            world.conflict_rng.setstate(_nested_tuple(states["conflict"]))
            policy_order = _ordered_mapping_keys(
                states.get("policy_order"), states["policies"], "policy RNG"
            )
            for key in policy_order:
                world.policy_rngs[str(key)].setstate(_nested_tuple(states["policies"][key]))
        elif "rng_state" in document:  # preserved for the historical v2 compatibility path
            world.rng.setstate(_nested_tuple(document["rng_state"]))
        return world

    def save_snapshot(self, path: Path) -> Path:
        """Publish a new snapshot and SHA-256 manifest without replacing existing files."""
        if path.exists() or path.with_suffix(path.suffix + ".manifest.json").exists():
            raise FileExistsError(f"refusing to overwrite shared-world snapshot: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        data = json.dumps(self.to_document(), indent=2, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        commit, dirty = _git_identity()
        manifest = {
            "format_version": SNAPSHOT_VERSION,
            "run_id": self.run_id,
            "goal": "03",
            "experiment": "shared-world",
            "seed": self.config.seed,
            "step_index": self.step_index,
            "created_utc": datetime.now(UTC).isoformat(),
            "git_commit": commit,
            "worktree_dirty": dirty,
            "configuration": asdict(self.config),
            "software": {"python": platform.python_version()},
            "device": "cpu",
            "artifacts": [{"path": path.name, "sha256": digest, "size_bytes": len(data)}],
        }
        _publish_new(path, data)
        _publish_new(manifest_path, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8"))
        return path

    @classmethod
    def load_snapshot(cls, path: Path) -> SharedWorld:
        manifest_path = path.with_suffix(path.suffix + ".manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != manifest["artifacts"][0]["sha256"]:
            raise ValueError("shared-world snapshot hash does not match its manifest")
        document = json.loads(data)
        world = cls.from_document(document)
        if manifest.get("format_version") not in {2, 3, 4, SNAPSHOT_VERSION}:
            raise ValueError("unsupported snapshot manifest version")
        if world.run_id != manifest["run_id"] or world.step_index != manifest["step_index"]:
            raise ValueError("snapshot identity does not match its manifest")
        return world


def _default_policy(_agent_id: str, config: WorldConfig) -> IndividualPolicy:
    return TabularQPolicy(
        config.learning_rate,
        config.discount_factor,
        config.exploration_rate,
        config.movement_cost,
        config.collection_cost,
        config.communication_cost,
        config.communication_mode == "autonomous",
        config.max_q_entries,
        config.max_policy_experiences,
    )


def _derive_seed(seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"genesis-world:{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _ordered_mapping_keys(raw_order: object, mapping: dict[str, Any], label: str) -> list[str]:
    """Validate explicit sequence metadata, or retain legacy parsed mapping order."""
    if raw_order is None:
        return [str(key) for key in mapping]
    if not isinstance(raw_order, list):
        raise ValueError(f"snapshot {label} order must be a sequence")
    order = [str(key) for key in raw_order]
    mapping_keys = {str(key) for key in mapping}
    if len(order) != len(set(order)) or set(order) != mapping_keys:
        raise ValueError(f"snapshot {label} order does not match its entries")
    return order


def _nested_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value


def _observation_state_document(observation: WorldObservation) -> dict[str, Any]:
    raw = asdict(observation)
    raw["known_facts"] = [
        {"observation": asdict(item.observation), "active": item.active}
        for item in observation.known_facts
    ]
    return cast(dict[str, Any], _json_compatible(raw))


def _observation_state_from_document(raw: dict[str, Any]) -> WorldObservation:
    data = dict(raw)
    data["neighbors"] = tuple(data["neighbors"])
    data["visible_resources"] = tuple(VisibleResource(**item) for item in data["visible_resources"])
    data["inventory"] = tuple(VisibleResource(**item) for item in data.get("inventory", ()))
    data["known_facts"] = tuple(
        KnownFact(
            Observation(
                **{
                    **item["observation"],
                    "provenance": tuple(item["observation"].get("provenance", ())),
                }
            ),
            bool(item["active"]),
        )
        for item in data.get("known_facts", ())
    )
    data["authorized_recipients"] = tuple(data.get("authorized_recipients", ()))
    return WorldObservation(**data)


def _action_document(action: AgentAction) -> dict[str, Any]:
    return {
        "kind": action.kind,
        "target": action.target,
        "observation": asdict(action.observation) if action.observation is not None else None,
    }


def _action_from_document(raw: dict[str, Any]) -> AgentAction:
    fact_data = raw.get("observation")
    fact = None
    if fact_data is not None:
        fact = Observation(**{**fact_data, "provenance": tuple(fact_data.get("provenance", ()))})
    return AgentAction(str(raw["kind"]), raw.get("target"), fact)


def _json_compatible(value: Any) -> Any:
    """Keep the in-memory document shape identical to a JSON round trip."""
    return json.loads(json.dumps(value, sort_keys=True))


def _publish_new(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        temporary.write_bytes(data)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _git_identity() -> tuple[str, bool | str]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"
