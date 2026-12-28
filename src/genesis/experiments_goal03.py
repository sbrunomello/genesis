"""Deterministic, bounded Goal 03 experiments and a small persistent world."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from genesis.cognition import process_memory_metrics
from genesis.cognitive_core import IndividualMemory, Observation
from genesis.shared_world import SharedWorld, WorldConfig
from genesis.tabular_policy import TabularQPolicy
from genesis.world_contracts import AgentAction, WorldObservation


def _write_run(
    goal: str,
    experiment: str,
    seed: int,
    config: dict[str, Any],
    result: dict[str, Any],
    started: float,
    run_id: str | None = None,
    cpu_started: float | None = None,
) -> Path:
    identifier = (
        run_id
        or f"{experiment}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    folder = Path("results/evidence") / goal / experiment / identifier
    folder.mkdir(parents=True, exist_ok=False)
    payload = {
        "run_id": identifier,
        "goal": goal,
        "experiment": experiment,
        "seed": seed,
        "created_utc": datetime.now(UTC).isoformat(),
        "config": config,
        "software": {"python": platform.python_version(), "torch": torch.__version__},
        "device": "cpu",
        "elapsed_seconds": time.perf_counter() - started,
        "cpu_process_time_seconds": (
            time.process_time() - cpu_started if cpu_started is not None else None
        ),
        "memory": process_memory_metrics(),
        "result": result,
    }
    output = folder / "result.json"
    output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    digest = hashlib.sha256(output.read_bytes()).hexdigest()
    dirty: bool | str
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
        dirty = "unknown"
    manifest = {
        "run_id": identifier,
        "goal": goal,
        "experiment": experiment,
        "seed": seed,
        "created_utc": payload["created_utc"],
        "git_commit": commit,
        "worktree_dirty": dirty,
        "configuration": config,
        "software_device": payload["software"],
        "device": "cpu",
        "source_sha256": {
            str(source): hashlib.sha256(source.read_bytes()).hexdigest()
            for source in sorted(Path("src/genesis").glob("*.py"))
        },
        "artifacts": [
            {"path": "result.json", "sha256": digest, "size_bytes": output.stat().st_size}
        ],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def _derive_experiment_seed(seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"genesis-experiment:{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass(slots=True)
class HybridRelationMemory:
    """Exact lookup for stored pairs with an inference-only neural fallback."""

    external: dict[int, int]
    fallback_model: nn.Module

    def query(self, key: int, features: torch.Tensor) -> tuple[int, str]:
        if key in self.external:
            return self.external[key], "external_memory"
        with torch.inference_mode():
            value = int(self.fallback_model(features.reshape(1, -1)).argmax(dim=1).item())
        return value, "neural_fallback"


def run_e03a(
    seed: int = 17,
    phases: int = 4,
    facts_per_phase: int = 8,
    updates_per_phase: int = 80,
    rule_name: str = "linear_shift",
    replay_capacity: int = 12,
) -> dict[str, Any]:
    """Compare frozen, sequential, replay, external-memory, and hybrid learners."""
    if (
        seed < 0
        or not 2 <= phases <= 8
        or not 2 <= facts_per_phase <= 32
        or not 1 <= updates_per_phase <= 500
        or rule_name not in {"linear_shift", "scaled_shift", "xor_shift"}
        or replay_capacity < 1
    ):
        raise ValueError("seed/phases/facts/updates outside bounded E03A limits")
    started = time.perf_counter()
    cpu_started = time.process_time()
    sequential_rng = random.Random(_derive_experiment_seed(seed, "e03a-sequential-sampling"))
    replay_rng = random.Random(_derive_experiment_seed(seed, "e03a-replay-sampling"))
    entity_count = facts_per_phase
    input_count = entity_count + phases
    pair_count = phases * entity_count
    features = torch.zeros(pair_count, input_count)
    targets = torch.empty(pair_count, dtype=torch.long)
    for relation in range(phases):
        for entity in range(entity_count):
            pair = relation * entity_count + entity
            features[pair, entity] = 1
            features[pair, entity_count + relation] = 1
            if rule_name == "linear_shift":
                target = entity + 3 * relation
            elif rule_name == "scaled_shift":
                target = 2 * entity + 3 * relation
            else:
                target = entity ^ (3 * relation)
            targets[pair] = target % entity_count
    # Each entity and relation is trained elsewhere; only their pair is held out.
    training_entities_by_phase = {
        relation: [
            entity
            for entity in range(entity_count)
            if (entity + relation) % min(4, entity_count) != 0
        ]
        for relation in range(phases)
    }
    held_out_entities_by_phase = {
        relation: [
            entity
            for entity in range(entity_count)
            if (entity + relation) % min(4, entity_count) == 0
        ]
        for relation in range(phases)
    }
    if any(not training_entities_by_phase[phase] for phase in range(phases)):
        raise ValueError("compositional split needs at least two training facts per relation")
    training_entities = training_entities_by_phase[0]
    held_out_entities = held_out_entities_by_phase[0]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(_derive_experiment_seed(seed, "e03a-model-initialization"))
        sequential = nn.Sequential(
            nn.Linear(input_count, 32), nn.Tanh(), nn.Linear(32, entity_count)
        )
        replay_model = nn.Sequential(
            nn.Linear(input_count, 32), nn.Tanh(), nn.Linear(32, entity_count)
        )
        frozen = nn.Sequential(nn.Linear(input_count, 32), nn.Tanh(), nn.Linear(32, entity_count))
    replay_model.load_state_dict(sequential.state_dict())
    frozen.load_state_dict(sequential.state_dict())
    sequential_optimizer = torch.optim.AdamW(sequential.parameters(), lr=0.02)
    replay_optimizer = torch.optim.AdamW(replay_model.parameters(), lr=0.02)
    seen: list[int] = []
    replay: list[int] = []
    external: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    initial_phase_accuracy: dict[str, list[float]] = {"sequential": [], "replay": []}
    held_out_seen: list[int] = []
    hybrid_policy = HybridRelationMemory(external, replay_model)
    for phase in range(phases):
        start = phase * entity_count
        phase_train_entities = training_entities_by_phase[phase]
        phase_holdout_entities = held_out_entities_by_phase[phase]
        new = [start + entity for entity in phase_train_entities]
        held_out = [start + entity for entity in phase_holdout_entities]
        held_out_seen.extend(held_out)
        batch_size = min(8, len(new))
        external.update({index: int(targets[index]) for index in new})
        seen.extend(new)
        training_started = time.perf_counter()
        for _ in range(updates_per_phase):
            sample = sequential_rng.sample(new, batch_size)
            sequential_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(sequential(features[sample]), targets[sample])
            cast(Any, loss).backward()
            sequential_optimizer.step()
        capacity = min(replay_capacity, pair_count - 1)
        phase_replay = (replay + new)[-capacity:]
        replay = phase_replay
        for _ in range(updates_per_phase):
            sample = (
                replay_rng.sample(replay, batch_size)
                if len(replay) >= batch_size
                else replay_rng.choices(replay, k=batch_size)
            )
            replay_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(replay_model(features[sample]), targets[sample])
            cast(Any, loss).backward()
            replay_optimizer.step()
        training_seconds = time.perf_counter() - training_started
        inference_started = time.perf_counter()
        with torch.inference_mode():
            sequential_prediction = sequential(features[seen]).argmax(dim=1).tolist()
            replay_prediction = replay_model(features[seen]).argmax(dim=1).tolist()
            frozen_prediction = frozen(features[seen]).argmax(dim=1).tolist()
            sequential_generalization = sequential(features[held_out_seen]).argmax(dim=1).tolist()
            replay_generalization = replay_model(features[held_out_seen]).argmax(dim=1).tolist()
            frozen_generalization = frozen(features[held_out_seen]).argmax(dim=1).tolist()
            prior = [index for index in seen if index not in new]
            sequential_retained = (
                sequential(features[prior]).argmax(dim=1).tolist() if prior else []
            )
            replay_retained = replay_model(features[prior]).argmax(dim=1).tolist() if prior else []
            sequential_acquired = sequential(features[new]).argmax(dim=1).tolist()
            replay_acquired = replay_model(features[new]).argmax(dim=1).tolist()
        inference_seconds = time.perf_counter() - inference_started
        memory_started = time.perf_counter()
        hybrid_seen = [hybrid_policy.query(index, features[index]) for index in seen]
        hybrid_holdout = [hybrid_policy.query(index, features[index]) for index in held_out_seen]
        external_prediction = [external.get(index) for index in seen]
        hybrid_seen_prediction = [prediction for prediction, _source in hybrid_seen]
        hybrid_holdout_prediction = [prediction for prediction, _source in hybrid_holdout]
        memory_lookup_seconds = time.perf_counter() - memory_started
        sequential_accuracy = sum(
            a == int(targets[i]) for i, a in zip(seen, sequential_prediction, strict=True)
        ) / len(seen)
        replay_accuracy = sum(
            a == int(targets[i]) for i, a in zip(seen, replay_prediction, strict=True)
        ) / len(seen)
        frozen_accuracy = sum(
            a == int(targets[i]) for i, a in zip(seen, frozen_prediction, strict=True)
        ) / len(seen)
        external_accuracy = sum(
            prediction == int(targets[index])
            for index, prediction in zip(seen, external_prediction, strict=True)
        ) / len(seen)
        sequential_gen = sum(
            a == int(targets[i])
            for i, a in zip(held_out_seen, sequential_generalization, strict=True)
        ) / len(held_out_seen)
        replay_gen = sum(
            a == int(targets[i]) for i, a in zip(held_out_seen, replay_generalization, strict=True)
        ) / len(held_out_seen)
        frozen_gen = sum(
            a == int(targets[i]) for i, a in zip(held_out_seen, frozen_generalization, strict=True)
        ) / len(held_out_seen)
        sequential_acquisition = sum(
            a == int(targets[i]) for i, a in zip(new, sequential_acquired, strict=True)
        ) / len(new)
        replay_acquisition = sum(
            a == int(targets[i]) for i, a in zip(new, replay_acquired, strict=True)
        ) / len(new)
        if phase:
            sequential_retention = sum(
                a == int(targets[i]) for i, a in zip(prior, sequential_retained, strict=True)
            ) / len(prior)
            replay_retention = sum(
                a == int(targets[i]) for i, a in zip(prior, replay_retained, strict=True)
            ) / len(prior)
            sequential_forgetting = (
                sum(initial_phase_accuracy["sequential"]) / phase - sequential_retention
            )
            replay_forgetting = sum(initial_phase_accuracy["replay"]) / phase - replay_retention
        else:
            sequential_retention = replay_retention = None
            sequential_forgetting = replay_forgetting = 0.0
        initial_phase_accuracy["sequential"].append(sequential_acquisition)
        initial_phase_accuracy["replay"].append(replay_acquisition)
        rows.append(
            {
                "phase": phase + 1,
                "facts_acquired": len(new),
                "batch_size": batch_size,
                "evaluated_facts": len(seen),
                "held_out_facts": len(held_out_seen),
                "new_held_out_facts": len(held_out),
                "frozen_baseline_accuracy": frozen_accuracy,
                "frozen_generalization_accuracy": frozen_gen,
                "sequential_neural_accuracy": sequential_accuracy,
                "sequential_acquisition_accuracy": sequential_acquisition,
                "sequential_retention_accuracy": sequential_retention,
                "sequential_forgetting": sequential_forgetting,
                "sequential_generalization_accuracy": sequential_gen,
                "replay_neural_accuracy": replay_accuracy,
                "replay_acquisition_accuracy": replay_acquisition,
                "replay_retention_accuracy": replay_retention,
                "replay_forgetting": replay_forgetting,
                "replay_generalization_accuracy": replay_gen,
                "external_memory_accuracy": external_accuracy,
                "external_memory_acquisition_accuracy": 1.0,
                "external_memory_retention_accuracy": 1.0 if prior else None,
                "external_memory_forgetting": 0.0,
                "external_memory_generalization_accuracy": 0.0,
                "hybrid_accuracy": sum(
                    prediction == int(targets[index])
                    for index, prediction in zip(seen, hybrid_seen_prediction, strict=True)
                )
                / len(seen),
                "hybrid_generalization_accuracy": sum(
                    prediction == int(targets[index])
                    for index, prediction in zip(
                        held_out_seen, hybrid_holdout_prediction, strict=True
                    )
                )
                / len(held_out_seen),
                "hybrid_acquisition_accuracy": 1.0,
                "hybrid_retention_accuracy": 1.0 if prior else None,
                "hybrid_forgetting": 0.0,
                "hybrid_memory_hits": len(seen),
                "hybrid_neural_fallbacks": len(held_out_seen),
                "neural_updates": (phase + 1) * updates_per_phase,
                "external_memory_facts": len(external),
                "external_memory_bytes_estimate": len(json.dumps(external).encode("utf-8")),
                "external_memory_lookup_seconds": memory_lookup_seconds,
                "training_seconds_this_phase": training_seconds,
                "inference_seconds": inference_seconds,
                "neural_parameters": sum(
                    parameter.numel() for parameter in replay_model.parameters()
                ),
                "neural_parameter_bytes": sum(
                    parameter.numel() * parameter.element_size()
                    for parameter in replay_model.parameters()
                ),
                "examples_processed_this_phase": updates_per_phase * batch_size,
                "cumulative_examples_processed": (phase + 1) * updates_per_phase * batch_size,
            }
        )
    config = {
        "seed": seed,
        "phases": phases,
        "entities": entity_count,
        "relations": phases,
        "facts_per_phase": len(training_entities),
        "held_out_entities_per_relation": len(held_out_entities),
        "updates_per_phase": updates_per_phase,
        "batch_size": min(8, len(training_entities)),
        "evaluation": "inference_mode",
        "replay_capacity": min(replay_capacity, pair_count - 1),
        "sequential_sampling_seed": _derive_experiment_seed(seed, "e03a-sequential-sampling"),
        "replay_sampling_seed": _derive_experiment_seed(seed, "e03a-replay-sampling"),
        "holdout_mode": "compositional_pair_holdout",
        "training_fact_count": sum(len(items) for items in training_entities_by_phase.values()),
        "held_out_pair_count": sum(len(items) for items in held_out_entities_by_phase.values()),
        "target_rule_name": rule_name,
        "note": "procedural compositional relation rule; no emergent behavior claim",
    }
    result = {
        "hypothesis": "external or hybrid memory may retain sequentially acquired exact relations",
        "rule_name": rule_name,
        "config": config,
        "groups": ["frozen", "sequential_neural", "neural_replay", "external_memory", "hybrid"],
        "phase_metrics": rows,
        "interpretation": "memory groups use exact lookup; neural groups use learned classifier",
        "limitations": [
            "finite synthetic compositional rule",
            "external memory cannot answer held-out entity/relation pairs",
            "compute is matched by update count and batch size, not optimizer state size",
        ],
    }
    artifact = _write_run("goal-03", "e03a", seed, config, result, started, cpu_started=cpu_started)
    return {"artifact": str(artifact), **result}


def run_e03b_legacy(
    seed: int = 29,
    agents: int = 4,
    condition: str = "useful",
    steps: int = 4,
    persist: Path | None = None,
) -> dict[str, Any]:
    """Run a bounded partial-observation resource world with explicit interventions."""
    if (
        seed < 0
        or not 2 <= agents <= 8
        or condition not in {"silent", "random", "useful", "oracle"}
        or not 2 <= steps <= 10
    ):
        raise ValueError("invalid E03B configuration")
    if persist and persist.exists():
        raise FileExistsError(f"refusing to overwrite persisted run: {persist}")
    started = time.perf_counter()
    cpu_started = time.process_time()
    rng = random.Random(seed)
    locations = [f"node-{index}" for index in range(agents)]
    target = locations[rng.randrange(agents)]
    memories = [
        IndividualMemory(f"agent-{index}", legacy_receive_overwrite=True) for index in range(agents)
    ]
    positions = list(locations)
    energy = [10 for _ in range(agents)]
    events: list[dict[str, Any]] = [{"step": 0, "type": "resource_placed", "location": target}]
    discoverer = locations.index(target)
    # Only an agent physically at the resource can perceive it in the non-oracle conditions.
    for index, memory in enumerate(memories):
        if index == discoverer or condition == "oracle":
            memory.observe(Observation("sensor:local", "resource", "located_at", target))
            events.append(
                {
                    "step": 0,
                    "type": "observation",
                    "agent": memory.owner_id,
                    "location": target,
                    "payload": {"subject": "resource", "relation": "located_at", "value": target},
                }
            )
    if condition in {"useful", "random"}:
        for receiver_index, receiver in enumerate(memories):
            if receiver_index == discoverer:
                continue
            if condition == "useful":
                item = Observation("discovery", "resource", "located_at", target)
                receiver.receive(item, memories[discoverer].owner_id)
                events.append(
                    {
                        "step": 0,
                        "type": "message",
                        "sender": memories[discoverer].owner_id,
                        "receiver": receiver.owner_id,
                        "content": "resource location",
                        "payload": {
                            "subject": "resource",
                            "relation": "located_at",
                            "value": target,
                        },
                        "virtual_cost": 1,
                    }
                )
            else:
                decoys = [location for location in locations if location != target]
                decoy = rng.choice(decoys)
                receiver.receive(
                    Observation("random-control", "resource", "located_at", decoy),
                    memories[discoverer].owner_id,
                )
                events.append(
                    {
                        "step": 0,
                        "type": "message",
                        "sender": memories[discoverer].owner_id,
                        "receiver": receiver.owner_id,
                        "content": "random location",
                        "payload": {
                            "subject": "resource",
                            "relation": "located_at",
                            "value": decoy,
                        },
                        "virtual_cost": 1,
                    }
                )
        energy[discoverer] -= agents - 1

    def run_action_phase(
        active_target: str, first_step: int, phase_steps: int, resource_units: int
    ) -> tuple[set[str], int]:
        collected: set[str] = set()
        remaining = resource_units
        for step in range(first_step, first_step + phase_steps):
            proposals: list[tuple[IndividualMemory, str | None, bool]] = []
            for memory in memories:
                belief = memory.query("resource", "located_at")
                agent_index = int(memory.owner_id.removeprefix("agent-"))
                destination = belief if belief else None
                if (
                    destination
                    and positions[agent_index] != destination
                    and energy[agent_index] > 0
                ):
                    current_index = locations.index(positions[agent_index])
                    target_index = locations.index(destination)
                    delta = (target_index - current_index) % agents
                    direction = 1 if delta <= agents // 2 else -1
                    next_location = locations[(current_index + direction) % agents]
                    positions[agent_index] = next_location
                    energy[agent_index] -= 1
                    events.append(
                        {
                            "step": step,
                            "type": "action",
                            "agent": memory.owner_id,
                            "action": "move",
                            "location": next_location,
                            "success": False,
                            "energy": energy[agent_index],
                        }
                    )
                    continue
                if not destination and energy[agent_index] > 0:
                    next_location = locations[
                        (locations.index(positions[agent_index]) + 1) % agents
                    ]
                    positions[agent_index] = next_location
                    energy[agent_index] -= 1
                    events.append(
                        {
                            "step": step,
                            "type": "action",
                            "agent": memory.owner_id,
                            "action": "explore",
                            "location": next_location,
                            "success": False,
                            "energy": energy[agent_index],
                        }
                    )
                    continue
                can_collect = (
                    bool(destination)
                    and destination == active_target
                    and positions[agent_index] == active_target
                    and memory.owner_id not in collected
                )
                proposals.append((memory, destination, can_collect))
            # Resolve simultaneous collection proposals in stable identity order.
            for memory, destination, can_collect in proposals:
                agent_index = int(memory.owner_id.removeprefix("agent-"))
                success = can_collect and remaining > 0 and energy[agent_index] >= 2
                if success:
                    remaining -= 1
                    energy[agent_index] -= 2
                    collected.add(memory.owner_id)
                events.append(
                    {
                        "step": step,
                        "type": "action",
                        "agent": memory.owner_id,
                        "action": "collect" if success else "explore",
                        "location": positions[agent_index],
                        "success": success,
                        "energy": energy[agent_index],
                        "resource_remaining": remaining,
                        "belief": destination,
                        "target": active_target,
                    }
                )
        return collected, remaining

    resource_capacity = max(1, agents // 2)
    initial_steps = max(1, steps // 2)
    initial_collected, initial_remaining = run_action_phase(
        target, 1, initial_steps, resource_capacity
    )
    previous_target = target
    # Relocate the resource to a different occupied node, creating a real local discovery.
    available_observers = [
        index for index, location in enumerate(positions) if location != previous_target
    ]
    if available_observers:
        change_discoverer = rng.choice(available_observers)
        target = positions[change_discoverer]
    else:
        change_discoverer = discoverer
        target = locations[(locations.index(previous_target) + 1) % agents]
    change_step = initial_steps + 1
    events.append(
        {
            "step": change_step,
            "type": "environment_changed",
            "previous_location": previous_target,
            "location": target,
            "resource_units": resource_capacity,
        }
    )
    if positions[change_discoverer] != target:
        positions[change_discoverer] = target
        energy[change_discoverer] -= 1
        events.append(
            {
                "step": change_step,
                "type": "action",
                "agent": memories[change_discoverer].owner_id,
                "action": "explore",
                "location": target,
                "success": False,
                "energy": energy[change_discoverer],
                "reason": "local sensor sweep after relocation",
            }
        )
    memories[change_discoverer].observe(
        Observation("sensor:local:after_change", "resource", "located_at", target)
    )
    events.append(
        {
            "step": change_step,
            "type": "observation",
            "agent": memories[change_discoverer].owner_id,
            "location": target,
            "payload": {"subject": "resource", "relation": "located_at", "value": target},
        }
    )
    if condition == "oracle":
        for index, memory in enumerate(memories):
            if index != change_discoverer:
                memory.observe(
                    Observation("control:authorized:after_change", "resource", "located_at", target)
                )
                events.append(
                    {
                        "step": change_step,
                        "type": "observation",
                        "agent": memory.owner_id,
                        "location": target,
                        "payload": {
                            "subject": "resource",
                            "relation": "located_at",
                            "value": target,
                        },
                        "privileged_control": True,
                    }
                )
    elif condition in {"useful", "random"}:
        for receiver_index, receiver in enumerate(memories):
            if receiver_index == change_discoverer:
                continue
            if condition == "useful":
                communicated_value = target
                content = "resource location after environment change"
                source = "discovery:after_change"
            else:
                decoys = [location for location in locations if location != target]
                communicated_value = rng.choice(decoys)
                content = "random location after environment change"
                source = "random-control:after_change"
            receiver.receive(
                Observation(source, "resource", "located_at", communicated_value),
                memories[change_discoverer].owner_id,
            )
            events.append(
                {
                    "step": change_step,
                    "type": "message",
                    "sender": memories[change_discoverer].owner_id,
                    "receiver": receiver.owner_id,
                    "content": content,
                    "payload": {
                        "subject": "resource",
                        "relation": "located_at",
                        "value": communicated_value,
                    },
                    "virtual_cost": 1,
                    "environment_phase": 2,
                }
            )
        energy[change_discoverer] -= agents - 1
    post_change_steps = steps - initial_steps
    post_change_collected, post_change_remaining = run_action_phase(
        target, change_step + 1, post_change_steps, resource_capacity
    )
    collected_agents = initial_collected | post_change_collected
    remaining_resource = post_change_remaining
    post_change_knowledge_owners = {
        memory.owner_id for memory in memories if memory.query("resource", "located_at") == target
    }
    total_message_bytes = sum(
        len(json.dumps(event.get("payload", {}), sort_keys=True).encode("utf-8"))
        for event in events
        if event["type"] == "message"
    )
    energy_consumed = agents * 10 - sum(energy)
    result = {
        "condition": condition,
        "resource_location": target,
        "initial_resource_location": previous_target,
        "agents": agents,
        "steps": steps,
        "collective_success": int(bool(collected_agents)),
        "initial_resource_collected": len(initial_collected),
        "post_change_resource_collected": len(post_change_collected),
        "resource_collected": len(initial_collected) + len(post_change_collected),
        "resource_capacity_total": resource_capacity * 2,
        "post_change_information_owners": len(post_change_knowledge_owners),
        "post_change_information_used": len(post_change_collected & post_change_knowledge_owners),
        "post_change_population_utilization": len(post_change_collected) / agents,
        "post_change_information_utilization": (
            len(post_change_collected & post_change_knowledge_owners)
            / len(post_change_knowledge_owners)
            if post_change_knowledge_owners
            else 0.0
        ),
        "resource_remaining": remaining_resource,
        "resource_efficiency": (len(initial_collected) + len(post_change_collected))
        / (resource_capacity * 2),
        "energy_consumed_virtual": energy_consumed,
        "energy_remaining": dict(zip((item.owner_id for item in memories), energy, strict=True)),
        "message_count": sum(event["type"] == "message" for event in events),
        "post_change_message_count": sum(
            event["type"] == "message" and event.get("environment_phase") == 2 for event in events
        ),
        "message_payload_bytes": total_message_bytes,
        "shared_knowledge_owners": sum(
            memory.query("resource", "located_at") == target for memory in memories
        ),
        "stale_current_belief_owners": agents - len(post_change_knowledge_owners),
        "environment_change_step": change_step,
        "individuals": [
            {
                "id": memory.owner_id,
                "position": positions[index],
                "energy": energy[index],
                "memories": [asdict(item) for item in memory.episodes],
            }
            for index, memory in enumerate(memories)
        ],
        "events": events,
        "policy_classification": "predefined lookup plus fixed explore fallback",
        "emergence_claim": False,
    }
    config = {
        "seed": seed,
        "agents": agents,
        "condition": condition,
        "steps": steps,
        "initial_phase_steps": initial_steps,
        "post_change_phase_steps": post_change_steps,
        "environment_change": "resource relocated to an occupied non-current node",
        "map_nodes": locations,
        "resource_count": 1,
        "resource_units": resource_capacity,
        "initial_energy_per_agent": 10,
        "move_cost": 1,
        "collect_cost": 2,
        "message_cost": 1,
        "communication_authorized": condition in {"useful", "random"},
    }
    artifact = _write_run("goal-03", "e03b", seed, config, result, started, cpu_started=cpu_started)
    if persist:
        if persist.exists():
            raise FileExistsError(f"refusing to overwrite persisted run: {persist}")
        persist.parent.mkdir(parents=True, exist_ok=True)
        persist.write_text(
            json.dumps({"config": config, "result": result}, indent=2), encoding="utf-8"
        )
    return {"artifact": str(artifact), **result}


class _ReferencePolicy:
    """Fixed rule baseline using only the same authorized observation interface."""

    def act(self, observation: WorldObservation, _rng: random.Random) -> AgentAction:
        for resource in observation.visible_resources:
            if resource.units > 0 and observation.energy >= 2:
                return AgentAction("collect", resource.resource_id)
        facts = [item.observation for item in observation.known_facts if item.active]
        for fact in facts:
            if fact.relation == "located_at" and fact.value != observation.node:
                return AgentAction("navigate", fact.value, fact)
        if facts and observation.authorized_recipients and observation.energy > 0:
            return AgentAction("communicate", observation.authorized_recipients[0], facts[0])
        return AgentAction("move-right")

    def learn(
        self,
        _observation: WorldObservation,
        _action: AgentAction,
        _reward: float,
        _next_observation: WorldObservation,
        _step: int,
    ) -> None:
        return

    def to_document(self) -> dict[str, Any]:
        return {"type": "predefined_reference"}


def _e03b_world(
    seed: int,
    condition: str,
    steps: int,
    *,
    policy_updates: bool,
    exploration_rate: float | None = None,
    execute: bool = True,
) -> tuple[SharedWorld, dict[str, Any]]:
    from genesis.tabular_policy import TabularQPolicy

    nodes = tuple(f"node-{index}" for index in range(6))
    agent_ids = tuple(f"agent-{index}" for index in range(4))
    scenario_rng = random.Random(_derive_experiment_seed(seed, "e03b-scenario"))
    relocation_target = scenario_rng.choice(("node-2", "node-3", "node-4"))
    starting_nodes = ("node-0", "node-1", relocation_target, "node-5")
    controlled = condition in {"content_truthful", "content_randomized"}
    silent = condition in {"learned_silent", "frozen_silent"}
    mode = (
        "controlled"
        if controlled
        else "disabled"
        if silent or condition == "oracle"
        else "autonomous"
    )
    config = WorldConfig(
        seed=seed,
        nodes=nodes,
        agent_ids=agent_ids,
        starting_nodes=starting_nodes,
        resource_sites=(("resource-0", "node-1", 3),),
        max_steps=steps,
        exploration_rate=(0.15 if exploration_rate is None else exploration_rate),
        communication_mode=mode,
        message_content_intervention="randomized"
        if condition == "content_randomized"
        else "truthful",
        authorized_communication_pairs=tuple(
            (sender, receiver)
            for sender in agent_ids
            for receiver in agent_ids
            if sender != receiver
        ),
    )

    def policy_factory(_agent_id: str, current: WorldConfig) -> TabularQPolicy:
        return TabularQPolicy(
            current.learning_rate,
            current.discount_factor,
            current.exploration_rate,
            current.movement_cost,
            current.collection_cost,
            current.communication_cost,
            current.communication_mode == "autonomous",
            current.max_q_entries,
            current.max_policy_experiences,
            policy_updates,
        )

    reference = (
        (lambda _agent_id, _config: _ReferencePolicy())
        if condition == "predefined_reference"
        else policy_factory
    )
    world = SharedWorld(
        config,
        run_id=f"e03b-{condition}-seed-{seed}-{uuid.uuid4().hex[:8]}",
        policy_factory=reference,
    )
    relocation_step = max(4, steps // 3)
    scenario = {
        "scenario_seed": seed,
        "initial_resource": ["node-1", 3],
        "relocation_step": relocation_step,
        "relocation_target": relocation_target,
        "initial_positions": dict(zip(agent_ids, starting_nodes, strict=True)),
        "config": asdict(config),
    }
    if execute:
        _execute_e03b_world(world, scenario, condition, steps)
    return world, scenario


def _execute_e03b_world(
    world: SharedWorld, scenario: dict[str, Any], condition: str, steps: int
) -> None:
    """Execute an already-created E03B episode using its configured controls."""
    nodes = world.config.nodes
    agent_ids = world.config.agent_ids
    relocation_target = str(scenario["relocation_target"])
    controlled = condition in {"content_truthful", "content_randomized"}
    relocation_step = int(scenario["relocation_step"])
    pending_intervention: tuple[str, str, Observation] | None = None
    contacted: set[str] = set()
    for _ in range(steps):
        if world.step_index == relocation_step:
            world.relocate_resource("resource-0", relocation_target, units=3)
        if condition == "oracle":
            target = str(world.resource_state["resource-0"]["node"])
            oracle_actions: dict[str, AgentAction] = {}
            for agent_id, agent in world.agents.items():
                if agent.node == target and int(world.resource_state["resource-0"]["units"]) > 0:
                    oracle_actions[agent_id] = AgentAction("collect", "resource-0")
                else:
                    current = nodes.index(agent.node)
                    delta = (nodes.index(target) - current) % len(nodes)
                    oracle_actions[agent_id] = AgentAction(
                        "move-right" if delta <= len(nodes) // 2 else "move-left"
                    )
            world.step(oracle_actions)
        else:
            selected = None
            if pending_intervention is not None:
                sender, receiver, fact = pending_intervention
                selected = {sender: AgentAction("communicate", receiver, fact)}
                pending_intervention = None
            world.step(selected, controlled_communication=selected is not None)
        if (
            controlled
            and world.step_index > relocation_step
            and len(contacted) < len(agent_ids) - 1
        ):
            direct_candidates = [
                (agent_id, fact)
                for agent_id, agent in world.agents.items()
                for fact, active in agent.memory.current_entries(world.step_index)
                if active
                and fact.direct
                and fact.subject == "resource-0"
                and fact.relation == "located_at"
                and fact.value == relocation_target
            ]
            for sender, fact in direct_candidates:
                receiver_id: str | None = next(
                    (
                        agent_id
                        for agent_id in agent_ids
                        if agent_id != sender and agent_id not in contacted
                    ),
                    None,
                )
                if receiver_id is not None:
                    pending_intervention = (sender, receiver_id, fact)
                    contacted.add(receiver_id)
                    break
    return None


def _e03b_metrics(world: SharedWorld, scenario: dict[str, Any]) -> dict[str, Any]:
    events = world.events
    actions = [event for event in events if event.get("type") == "action"]
    messages_sent = [event for event in events if event.get("type") == "message_sent"]
    messages_received = [event for event in events if event.get("type") == "message_received"]
    collected = [
        event for event in actions if event.get("action") == "collect" and event.get("success")
    ]
    used = [event for event in events if event.get("type") == "resource_used"]
    relocation_step = int(scenario["relocation_step"])
    virtual_energy_spent = sum(int(event.get("virtual_cost", 0)) for event in actions)
    initial_capacity = sum(int(site[2]) for site in world.config.resource_sites)
    capacity_added = sum(
        int(event.get("capacity_added", 0))
        for event in events
        if event.get("type") in {"environment_changed", "resource_regenerated"}
    )
    discarded = sum(
        int(event.get("discarded_units", 0))
        for event in events
        if event.get("type") == "environment_changed"
    )
    remaining_patch = sum(int(state["units"]) for state in world.resource_state.values())
    remaining_inventory = sum(sum(agent.inventory.values()) for agent in world.agents.values())
    consumed = sum(int(event["units"]) for event in used)
    active_information = sum(
        active
        for agent in world.agents.values()
        for _fact, active in agent.memory.current_entries(world.step_index)
    )
    stale_information = sum(
        not active
        for agent in world.agents.values()
        for _fact, active in agent.memory.current_entries(world.step_index)
    )
    message_receiver_ids = {
        str(event["receiver"]) for event in messages_received if event.get("valid")
    }
    collections_after_receipt = sum(
        event["agent"] in message_receiver_ids
        and any(
            prior.get("type") == "message_received"
            and prior.get("receiver") == event["agent"]
            and prior.get("valid")
            and prior["step"] <= event["step"]
            for prior in events
        )
        for event in collected
    )
    tabular_policies = [
        agent.policy for agent in world.agents.values() if isinstance(agent.policy, TabularQPolicy)
    ]
    learned_state_count = sum(len(policy.learned_q_state_keys) for policy in tabular_policies)
    learned_states_visited = sum(len(policy.learned_q_state_visits) for policy in tabular_policies)
    learned_q_decisions = sum(policy.learned_q_decision_count for policy in tabular_policies)
    policy_decisions = sum(policy.decision_count for policy in tabular_policies)
    return {
        "steps": world.step_index,
        "resource_collected": len(collected),
        "resource_collected_before_change": sum(
            event["step"] < relocation_step for event in collected
        ),
        "resource_collected_after_change": sum(
            event["step"] >= relocation_step for event in collected
        ),
        "resource_used": consumed,
        "resource_remaining": remaining_patch,
        "resource_in_inventory": remaining_inventory,
        "resource_discarded": discarded,
        "resource_capacity_initial": initial_capacity,
        "resource_capacity_added": capacity_added,
        "resource_capacity_total": initial_capacity + capacity_added,
        "resource_conservation_error": initial_capacity
        + capacity_added
        - remaining_patch
        - remaining_inventory
        - consumed
        - discarded,
        "energy_remaining": {key: agent.energy for key, agent in world.agents.items()},
        "virtual_energy_spent": virtual_energy_spent,
        "collection_per_virtual_energy": (
            len(collected) / virtual_energy_spent if virtual_energy_spent else None
        ),
        "active_agent_steps": sum(event.get("energy", 0) > 0 for event in actions),
        "active_information_entries": active_information,
        "stale_information_entries": stale_information,
        "message_proposals": sum(event.get("action") == "communicate" for event in actions),
        "messages_sent": len(messages_sent),
        "messages_received": len(messages_received),
        "valid_messages_received": sum(bool(event.get("valid")) for event in messages_received),
        "invalid_messages_received": sum(
            not bool(event.get("valid")) for event in messages_received
        ),
        "message_payload_bytes": sum(int(event.get("payload_bytes", 0)) for event in messages_sent),
        "message_virtual_energy_cost": sum(
            int(event.get("virtual_cost", 0)) for event in messages_sent
        ),
        "navigation_from_received_information": sum(
            event.get("action") == "navigate" and event.get("knowledge_sender") is not None
            for event in actions
        ),
        "collections_by_valid_message_receiver": collections_after_receipt,
        "agent_positions": {key: agent.node for key, agent in world.agents.items()},
        "agent_q_entries": {key: len(agent.q_values) for key, agent in world.agents.items()},
        "agent_experience_counts": {
            key: len(agent.experiences) for key, agent in world.agents.items()
        },
        "policy_decisions": policy_decisions,
        "learned_q_state_decisions": learned_q_decisions,
        "learned_q_state_count": learned_state_count,
        "learned_q_states_visited": learned_states_visited,
        "learned_q_state_coverage": (
            learned_states_visited / learned_state_count if learned_state_count else 0.0
        ),
        "evaluation_exploration_rate": world.config.exploration_rate,
        "learning_update_events": sum(event.get("type") == "learning_update" for event in events),
    }


def run_e03b_world(
    seed: int, condition: str, steps: int = 24, persist: bool = True
) -> dict[str, Any]:
    """Train in one episode, then evaluate the learned/frozen policy in a new scenario."""
    conditions = {
        "learned_silent",
        "frozen_silent",
        "learned_autonomous",
        "frozen_autonomous",
        "predefined_reference",
        "content_truthful",
        "content_randomized",
        "oracle",
    }
    if seed < 0 or steps < 8 or condition not in conditions:
        raise ValueError("invalid integrated E03B seed, condition, or horizon")
    started = time.perf_counter()
    cpu_started = time.process_time()
    learned = condition in {"learned_silent", "learned_autonomous"}
    training, training_scenario = _e03b_world(seed, condition, steps, policy_updates=learned)
    training_metrics = _e03b_metrics(training, training_scenario)
    evaluation_seed = _derive_experiment_seed(seed, "e03b-heldout-evaluation")
    evaluation, evaluation_scenario = _e03b_world(
        evaluation_seed,
        condition,
        steps,
        policy_updates=False,
        exploration_rate=0.0,
        execute=False,
    )
    if learned:
        for agent_id in evaluation.config.agent_ids:
            trained = training.agents[agent_id].policy
            evaluated = evaluation.agents[agent_id].policy
            if hasattr(trained, "export_learned_state") and hasattr(
                evaluated, "load_learned_state"
            ):
                evaluated.load_learned_state(trained.export_learned_state())
    _execute_e03b_world(evaluation, evaluation_scenario, condition, steps)
    eval_metrics = _e03b_metrics(evaluation, evaluation_scenario)
    result: dict[str, Any] = {
        "condition": condition,
        "event_schema_version": 4,
        "agents": len(evaluation.config.agent_ids),
        "agent_ids": list(evaluation.config.agent_ids),
        "training_seed": seed,
        "evaluation_seed": evaluation_seed,
        "config": asdict(evaluation.config),
        "hypothesis": (
            "distributed local knowledge may change held-out resource access through communication"
        ),
        "training": {"scenario": training_scenario, "metrics": training_metrics},
        "evaluation": {"scenario": evaluation_scenario, "metrics": eval_metrics},
        "scenario": evaluation_scenario,
        "metrics": eval_metrics,
        "events": evaluation.events,
        "controls": sorted(conditions),
        "control_definition": {
            "learned": (
                "Q updates occur online during training; parameters are frozen "
                "in a distinct evaluation episode"
            ),
            "frozen": (
                "Q updates are disabled during training and evaluation; owner memory still "
                "changes with observations and messages"
            ),
            "predefined_reference": "fixed local-observation rule; not learned",
            "content_truthful": (
                "external controlled intervention sends direct observed facts to distinct receivers"
            ),
            "content_randomized": (
                "same controlled schedule; channel independently randomizes payload location"
            ),
            "oracle": "privileged external action controller knows the current resource location",
            "evaluation_exploration": "disabled (epsilon=0) for all conditions",
            "evaluation_memory": (
                "individual episodic and semantic memories start empty and update only from "
                "observations and authorized delivered messages during evaluation"
            ),
        },
        "interpretation_limit": (
            "message counts and provenance associations alone do not establish causal "
            "learning or emergence"
        ),
    }
    if persist:
        artifact = _write_run(
            "goal-03",
            "e03b-stabilized",
            seed,
            {
                "condition": condition,
                "steps_per_episode": steps,
                "training_scenario": training_scenario,
                "evaluation_scenario": evaluation_scenario,
            },
            result,
            started,
            f"e03b-{condition}-{seed}-{uuid.uuid4().hex[:8]}",
            cpu_started,
        )
        result["artifact"] = str(artifact)
    return result


# Kept as an explicit compatibility alias for tests and historical reproductions.
run_e03b = run_e03b_legacy
