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
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from genesis.cognitive_core import IndividualMemory, Observation
from genesis.tabular_policy import IndividualPolicy, TabularQPolicy
from genesis.world_contracts import AgentAction, KnownFact, VisibleResource, WorldObservation

SNAPSHOT_VERSION = 3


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
    max_message_bytes: int = 512
    communication_enabled: bool = True
    message_content_intervention: str = "truthful"
    authorized_communication_pairs: tuple[tuple[str, str], ...] = ()
    conflict_resolution: str = "stable_id"
    information_transfer_reward: float = 0.25
    learning_rate: float = 0.25
    discount_factor: float = 0.9
    exploration_rate: float = 0.15

    def __post_init__(self) -> None:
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
        if not 1 <= self.knowledge_ttl_steps <= 100_000 or self.max_memory_episodes < 1:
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
        if self.information_transfer_reward < 0:
            raise ValueError("information transfer reward must be non-negative")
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
                IndividualMemory(agent_id, max_episodes=config.max_memory_episodes),
                (policy_factory or _default_policy)(agent_id, config),
            )
            for index, agent_id in enumerate(config.agent_ids)
        }
        self.events: list[dict[str, Any]] = []
        self._pending_messages: list[dict[str, Any]] = []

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
            if other_id != agent_id and self._communication_authorized(agent_id, other_id)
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

    def step(self, actions: dict[str, AgentAction] | None = None) -> list[dict[str, Any]]:
        """Resolve one simultaneous action round and learn from its consequences."""
        if self.step_index >= self.config.max_steps:
            raise RuntimeError("world reached configured max_steps")
        if actions is not None and set(actions) - self.agents.keys():
            raise ValueError("actions contain an unknown agent identifier")
        start = len(self.events)
        observations = {agent_id: self.sensor_view(agent_id) for agent_id in self.agents}
        for agent_id, observation in observations.items():
            agent = self.agents[agent_id]
            for resource in observation.visible_resources:
                for relation, value in (
                    ("located_at", observation.node),
                    ("units", str(resource.units)),
                ):
                    item = Observation(
                        "sensor:local",
                        resource.resource_id,
                        relation,
                        value,
                        observed_step=self.step_index,
                        observer_id=agent_id,
                        valid_until_step=self.step_index + self.config.knowledge_ttl_steps,
                    )
                    agent.memory.observe(item)
                self.events.append(
                    {
                        "step": self.step_index,
                        "type": "observation",
                        "agent": agent_id,
                        "node": observation.node,
                        "resource": resource.resource_id,
                        "units": resource.units,
                    }
                )
        for message in self._pending_messages:
            receiver = self.agents[str(message["receiver"])]
            fact_data = message["observation"]
            receiver.memory.receive(
                Observation(**fact_data), str(message["sender"]), received_step=self.step_index
            )
            self.events.append(
                {
                    "step": self.step_index,
                    "type": "message_received",
                    "sender": message["sender"],
                    "receiver": message["receiver"],
                    "payload": fact_data,
                }
            )
        self._pending_messages.clear()
        observations = {agent_id: self.sensor_view(agent_id) for agent_id in self.agents}
        chosen = {
            agent_id: (
                actions[agent_id]
                if actions is not None and agent_id in actions
                else self.agents[agent_id].policy.act(observation, self.policy_rngs[agent_id])
            )
            for agent_id, observation in observations.items()
        }
        resource_delta: dict[str, int] = {}
        collected_by_agent: dict[str, str] = {}
        reward: dict[str, float] = {agent_id: -0.01 for agent_id in self.agents}
        resolution_order = sorted(chosen)
        if self.config.conflict_resolution == "seeded_random":
            self.conflict_rng.shuffle(resolution_order)
        for agent_id in resolution_order:
            action = chosen[agent_id]
            agent = self.agents[agent_id]
            observation = observations[agent_id]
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
            event: dict[str, Any] = {
                "step": self.step_index,
                "type": "action",
                "agent": agent_id,
                "action": action.kind,
                "node": agent.node,
                "energy": agent.energy,
                "success": False,
            }
            if (
                action.kind in {"move-left", "move-right", "navigate"}
                and agent.energy >= self.config.movement_cost
            ):
                current = self.config.nodes.index(agent.node)
                delta = -1 if action.kind == "move-left" else 1
                if action.kind == "navigate":
                    fact = action.observation
                    if (
                        fact is None
                        or fact.relation != "located_at"
                        or fact.value not in self.config.nodes
                        or agent.memory.query(fact.subject, fact.relation, self.step_index)
                        != fact.value
                    ):
                        raise ValueError("navigate requires an active owner-scoped location fact")
                    target_index = self.config.nodes.index(fact.value)
                    right = (target_index - current) % len(self.config.nodes)
                    delta = 1 if right <= len(self.config.nodes) // 2 else -1
                destination = self.config.nodes[(current + delta) % len(self.config.nodes)]
                agent.node = destination
                agent.energy -= self.config.movement_cost
                event.update(node=destination, energy=agent.energy, success=True)
                if action.kind == "navigate" and action.observation is not None:
                    event["knowledge_source"] = action.observation.source
                    event["knowledge_sender"] = action.observation.source_agent
                    event["knowledge_observed_step"] = action.observation.observed_step
            elif action.kind == "collect" and action.target:
                target = self.resource_state.get(action.target)
                direct = any(
                    item.resource_id == action.target for item in observation.visible_resources
                )
                if (
                    target is not None
                    and direct
                    and int(target["units"]) - resource_delta.get(action.target, 0) > 0
                    and agent.energy >= self.config.collection_cost
                ):
                    resource_delta[action.target] = resource_delta.get(action.target, 0) + 1
                    agent.energy -= self.config.collection_cost
                    agent.inventory[action.target] = agent.inventory.get(action.target, 0) + 1
                    collected_by_agent[agent_id] = action.target
                    reward[agent_id] = 1.0
                    event["success"] = True
                    event["resource"] = action.target
                    event["energy"] = agent.energy
            elif action.kind == "use" and action.target:
                amount = agent.inventory.get(action.target, 0)
                if amount > 0 and agent.energy < self.config.energy_capacity:
                    agent.inventory[action.target] = amount - 1
                    agent.energy = min(
                        self.config.energy_capacity, agent.energy + self.config.resource_energy_gain
                    )
                    reward[agent_id] = 0.5
                    event.update(success=True, resource=action.target, energy=agent.energy)
            elif action.kind == "communicate" and action.target and action.observation:
                candidate_receiver = self.agents.get(action.target)
                fact = action.observation
                known_value = agent.memory.query(fact.subject, fact.relation)
                if (
                    candidate_receiver is not None
                    and candidate_receiver.agent_id != agent_id
                    and self._communication_authorized(agent_id, candidate_receiver.agent_id)
                    and any(
                        item == fact and active
                        for item, active in agent.memory.current_entries(self.step_index)
                    )
                    and known_value == fact.value
                    and agent.energy >= self.config.communication_cost
                    and len(json.dumps(asdict(fact), sort_keys=True).encode("utf-8"))
                    <= self.config.max_message_bytes
                ):
                    outgoing = fact
                    if (
                        self.config.message_content_intervention != "truthful"
                        and fact.relation == "located_at"
                    ):
                        choices = list(self.config.nodes)
                        if self.config.message_content_intervention == "deliberately_wrong":
                            choices = [node for node in choices if node != fact.value]
                        outgoing = Observation(
                            "intervention:" + self.config.message_content_intervention,
                            fact.subject,
                            fact.relation,
                            self.communication_rng.choice(choices),
                            confidence=fact.confidence,
                            observed_step=fact.observed_step,
                            observer_id=fact.observer_id,
                            direct=False,
                            provenance=fact.provenance,
                            valid_until_step=fact.valid_until_step,
                        )
                    agent.energy -= self.config.communication_cost
                    self._pending_messages.append(
                        {
                            "sender": agent_id,
                            "receiver": candidate_receiver.agent_id,
                            "observation": _json_compatible(asdict(outgoing)),
                        }
                    )
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "message_sent",
                            "sender": agent_id,
                            "receiver": candidate_receiver.agent_id,
                            "payload": _json_compatible(asdict(outgoing)),
                            "virtual_cost": self.config.communication_cost,
                        }
                    )
                    event["success"] = True
                    event["receiver"] = candidate_receiver.agent_id
                    event["payload"] = _json_compatible(asdict(outgoing))
                    event["energy"] = agent.energy
            elif action.kind == "wait":
                event["success"] = True
            self.events.append(event)
        for resource_id, collected in resource_delta.items():
            self.resource_state[resource_id]["units"] = max(
                0, int(self.resource_state[resource_id]["units"]) - collected
            )
        for _resource_id, state in self.resource_state.items():
            if (
                self.config.resource_regeneration_interval > 0
                and self.step_index > 0
                and self.step_index % self.config.resource_regeneration_interval == 0
            ):
                state["units"] = min(
                    1000, int(state["units"]) + self.config.resource_regeneration_units
                )
        for agent_id, resource_id in collected_by_agent.items():
            self.events.append(
                {
                    "step": self.step_index,
                    "type": "resource_collected",
                    "agent": agent_id,
                    "resource": resource_id,
                    "remaining": self.resource_state[resource_id]["units"],
                }
            )
        for agent_id, action in chosen.items():
            agent = self.agents[agent_id]
            previous = observations[agent_id]
            next_observation = self.sensor_view(agent_id)
            agent.policy.learn(
                previous, action, reward[agent_id], next_observation, self.step_index
            )
        self.step_index += 1
        return self.events[start:]

    def relocate_resource(self, resource_id: str, node: str, units: int | None = None) -> None:
        """Apply an explicit environmental intervention and record its consequence."""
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
                "node": node,
                "units": new_units,
            }
        )

    def to_document(self) -> dict[str, Any]:
        return {
            "format_version": SNAPSHOT_VERSION,
            "run_id": self.run_id,
            "config": asdict(self.config),
            "step_index": self.step_index,
            "resource_state": self.resource_state,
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
                    "memory": agent.memory.to_document(),
                    "policy": agent.policy.to_document(),
                }
                for agent_id, agent in self.agents.items()
            },
            "events": self.events,
            "pending_messages": _json_compatible(self._pending_messages),
            "rng_states": {
                "environment": self.environment_rng.getstate(),
                "intervention": self.intervention_rng.getstate(),
                "communication": self.communication_rng.getstate(),
                "conflict": self.conflict_rng.getstate(),
                "policies": {key: rng.getstate() for key, rng in self.policy_rngs.items()},
            },
        }

    @classmethod
    def from_document(cls, document: dict[str, Any]) -> SharedWorld:
        if document.get("format_version") != SNAPSHOT_VERSION:
            raise ValueError("unsupported shared-world snapshot version")
        raw = dict(document["config"])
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
        world.resource_state = {
            str(key): {"node": str(value["node"]), "units": int(value["units"])}
            for key, value in document["resource_state"].items()
        }
        if set(world.resource_state) != {item[0] for item in config.resource_sites}:
            raise ValueError("snapshot resources do not match configuration")
        for resource in world.resource_state.values():
            if str(resource["node"]) not in config.nodes or not 0 <= int(resource["units"]) <= 1000:
                raise ValueError("snapshot contains invalid resource state")
        for agent_id, raw_agent in document["agents"].items():
            node = str(raw_agent["node"])
            energy = int(raw_agent["energy"])
            if node not in config.nodes or not 0 <= energy <= config.energy_capacity:
                raise ValueError("snapshot contains invalid agent body state")
            if "memory" in raw_agent:
                memory = IndividualMemory.from_document(raw_agent["memory"])
                if memory.owner_id != str(agent_id):
                    raise ValueError("snapshot contains cross-owner memory")
            else:
                memory = IndividualMemory(str(agent_id), max_episodes=config.max_memory_episodes)
                for item in raw_agent.get("memory_episodes", []):
                    memory.observe(Observation(**item))
            inventory = {
                str(key): int(value) for key, value in raw_agent.get("inventory", {}).items()
            }
            if any(
                key not in world.resource_state or value < 0 for key, value in inventory.items()
            ):
                raise ValueError("snapshot contains invalid agent inventory")
            world.agents[str(agent_id)] = WorldAgent(
                str(agent_id),
                node,
                energy,
                memory,
                TabularQPolicy.from_document(raw_agent["policy"]),
                inventory,
            )
        world.events = list(document["events"])
        world._pending_messages = list(document["pending_messages"])
        if "rng_states" in document:
            states = document["rng_states"]
            world.environment_rng.setstate(_nested_tuple(states["environment"]))
            world.intervention_rng.setstate(_nested_tuple(states["intervention"]))
            world.communication_rng.setstate(_nested_tuple(states["communication"]))
            world.conflict_rng.setstate(_nested_tuple(states["conflict"]))
            for key, state in states["policies"].items():
                world.policy_rngs[str(key)].setstate(_nested_tuple(state))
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
        world = cls.from_document(json.loads(data))
        if world.run_id != manifest["run_id"] or world.step_index != manifest["step_index"]:
            raise ValueError("snapshot identity does not match its manifest")
        return world


def _default_policy(_agent_id: str, config: WorldConfig) -> IndividualPolicy:
    return TabularQPolicy(
        config.learning_rate,
        config.discount_factor,
        config.exploration_rate,
        config.collection_cost,
        config.communication_cost,
        config.communication_enabled,
    )


def _derive_seed(seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"genesis-world:{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _nested_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value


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
