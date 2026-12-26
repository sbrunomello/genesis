"""Small persistent graph world with local sensors and independent learned policies."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from genesis.cognitive_core import IndividualMemory, Observation

SNAPSHOT_VERSION = 1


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
    movement_cost: int = 1
    collection_cost: int = 2
    communication_cost: int = 1
    max_message_bytes: int = 512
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
            self.initial_energy < 1
            or min(self.movement_cost, self.collection_cost, self.communication_cost) < 0
        ):
            raise ValueError("energy must be positive and action costs non-negative")
        if not 16 <= self.max_message_bytes <= 4096:
            raise ValueError("max_message_bytes must be in 16..4096")
        if not 0.0 < self.learning_rate <= 1.0:
            raise ValueError("learning_rate must be in (0, 1]")
        if not 0.0 <= self.discount_factor <= 1.0:
            raise ValueError("discount_factor must be in [0, 1]")
        if not 0.0 <= self.exploration_rate <= 1.0:
            raise ValueError("exploration_rate must be in [0, 1]")


@dataclass(frozen=True, slots=True)
class VisibleResource:
    resource_id: str
    units: int


@dataclass(frozen=True, slots=True)
class WorldObservation:
    """Sensor output available to exactly one individual at a simulation step."""

    observer_id: str
    step: int
    node: str
    neighbors: tuple[str, str]
    energy: int
    visible_resources: tuple[VisibleResource, ...]


@dataclass(frozen=True, slots=True)
class AgentAction:
    """Action request accepted by the environment's actuator boundary."""

    kind: str
    target: str | None = None
    observation: Observation | None = None


@dataclass(slots=True)
class WorldAgent:
    agent_id: str
    node: str
    energy: int
    memory: IndividualMemory
    q_values: dict[str, float] = field(default_factory=dict)
    experiences: list[dict[str, Any]] = field(default_factory=list)


class SharedWorld:
    """Deterministic, resumable ring world with owner-scoped Q-learning agents."""

    def __init__(self, config: WorldConfig, run_id: str | None = None) -> None:
        self.config = config
        self.run_id = (
            run_id or f"world-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
        )
        self.rng = random.Random(config.seed)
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
                IndividualMemory(agent_id),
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
            if item["node"] == agent.node and int(item["units"]) > 0
        )
        return WorldObservation(
            agent_id, self.step_index, agent.node, neighbors, agent.energy, visible
        )

    def _state_key(self, observation: WorldObservation) -> str:
        """Encode only local percepts so a policy does not learn map-specific node names."""
        visible = ",".join(
            f"{item.resource_id}:{item.units}" for item in observation.visible_resources
        )
        return f"resources={visible}|energy={min(observation.energy, 3)}"

    def _available_actions(self, observation: WorldObservation) -> tuple[str, ...]:
        actions = ["move-left", "move-right", "wait"]
        if observation.visible_resources and observation.energy >= self.config.collection_cost:
            actions.append("collect")
        return tuple(actions)

    def _choose_action(self, agent: WorldAgent, observation: WorldObservation) -> AgentAction:
        if observation.energy <= 0:
            return AgentAction("wait")
        state = self._state_key(observation)
        available = self._available_actions(observation)
        if self.rng.random() < self.config.exploration_rate:
            selected = self.rng.choice(available)
        else:
            values = [agent.q_values.get(f"{state}|{action}", 0.0) for action in available]
            best = max(values)
            selected = self.rng.choice(
                [action for action, value in zip(available, values, strict=True) if value == best]
            )
        resource_id = (
            observation.visible_resources[0].resource_id if observation.visible_resources else None
        )
        return AgentAction(selected, resource_id)

    def step(self, actions: dict[str, AgentAction] | None = None) -> list[dict[str, Any]]:
        """Resolve one simultaneous action round and learn from its consequences."""
        if self.step_index >= self.config.max_steps:
            raise RuntimeError("world reached configured max_steps")
        if actions is not None and set(actions) - self.agents.keys():
            raise ValueError("actions contain an unknown agent identifier")
        start = len(self.events)
        observations = {agent_id: self.sensor_view(agent_id) for agent_id in self.agents}
        for agent_id, observation in observations.items():
            for resource in observation.visible_resources:
                item = Observation(
                    "sensor:local", resource.resource_id, "located_at", observation.node
                )
                self.agents[agent_id].memory.observe(item)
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
            receiver.memory.receive(Observation(**fact_data), str(message["sender"]))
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
        chosen = {
            agent_id: (
                actions[agent_id]
                if actions is not None and agent_id in actions
                else self._choose_action(self.agents[agent_id], observation)
            )
            for agent_id, observation in observations.items()
        }
        resource_delta: dict[str, int] = {}
        reward: dict[str, float] = {agent_id: -0.01 for agent_id in self.agents}
        for agent_id, action in sorted(chosen.items()):
            agent = self.agents[agent_id]
            observation = observations[agent_id]
            if action.kind not in {"move-left", "move-right", "collect", "wait", "communicate"}:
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
            if action.kind.startswith("move-") and agent.energy >= self.config.movement_cost:
                current = self.config.nodes.index(agent.node)
                delta = -1 if action.kind == "move-left" else 1
                destination = self.config.nodes[(current + delta) % len(self.config.nodes)]
                agent.node = destination
                agent.energy -= self.config.movement_cost
                event.update(node=destination, energy=agent.energy, success=True)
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
                    reward[agent_id] = 1.0
                    event["success"] = True
                    event["resource"] = action.target
                    event["energy"] = agent.energy
            elif action.kind == "communicate" and action.target and action.observation:
                candidate_receiver = self.agents.get(action.target)
                fact = action.observation
                known_value = agent.memory.query(fact.subject, fact.relation)
                if (
                    candidate_receiver is not None
                    and candidate_receiver.agent_id != agent_id
                    and known_value == fact.value
                    and agent.energy >= self.config.communication_cost
                    and len(json.dumps(asdict(fact), sort_keys=True).encode("utf-8"))
                    <= self.config.max_message_bytes
                ):
                    agent.energy -= self.config.communication_cost
                    self._pending_messages.append(
                        {
                            "sender": agent_id,
                            "receiver": candidate_receiver.agent_id,
                            "observation": asdict(fact),
                        }
                    )
                    self.events.append(
                        {
                            "step": self.step_index,
                            "type": "message_sent",
                            "sender": agent_id,
                            "receiver": candidate_receiver.agent_id,
                            "payload": asdict(fact),
                            "virtual_cost": self.config.communication_cost,
                        }
                    )
                    event["success"] = True
                    event["receiver"] = candidate_receiver.agent_id
                    event["payload"] = asdict(fact)
                    event["energy"] = agent.energy
            self.events.append(event)
        for resource_id, collected in resource_delta.items():
            self.resource_state[resource_id]["units"] = max(
                0, int(self.resource_state[resource_id]["units"]) - collected
            )
        for agent_id, action in chosen.items():
            agent = self.agents[agent_id]
            previous = observations[agent_id]
            next_observation = self.sensor_view(agent_id)
            current_key = self._state_key(previous)
            action_key = f"{current_key}|{action.kind}"
            next_actions = (
                self._available_actions(next_observation) if agent.energy > 0 else ("wait",)
            )
            future = max(
                (
                    agent.q_values.get(f"{self._state_key(next_observation)}|{item}", 0.0)
                    for item in next_actions
                ),
                default=0.0,
            )
            old = agent.q_values.get(action_key, 0.0)
            agent.q_values[action_key] = old + self.config.learning_rate * (
                reward[agent_id] + self.config.discount_factor * future - old
            )
            experience = {
                "step": self.step_index,
                "observation_state": current_key,
                "action": action.kind,
                "reward": reward[agent_id],
                "next_state": self._state_key(next_observation),
            }
            agent.experiences.append(experience)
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
                    "memory_episodes": [asdict(item) for item in agent.memory.episodes],
                    "q_values": agent.q_values,
                    "experiences": agent.experiences,
                }
                for agent_id, agent in self.agents.items()
            },
            "events": self.events,
            "pending_messages": self._pending_messages,
            "rng_state": self.rng.getstate(),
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
            if node not in config.nodes or not 0 <= energy <= config.initial_energy:
                raise ValueError("snapshot contains invalid agent body state")
            memory = IndividualMemory(str(agent_id))
            for item in raw_agent["memory_episodes"]:
                memory.observe(Observation(**item))
            world.agents[str(agent_id)] = WorldAgent(
                str(agent_id),
                node,
                energy,
                memory,
                {str(key): float(value) for key, value in raw_agent["q_values"].items()},
                list(raw_agent["experiences"]),
            )
        world.events = list(document["events"])
        world._pending_messages = list(document["pending_messages"])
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


def _nested_tuple(value: Any) -> Any:
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value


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
