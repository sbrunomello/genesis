"""Deterministic, bounded Goal 03 experiments and a small persistent world."""

from __future__ import annotations

import hashlib
import json
import platform
import random
import subprocess
import time
import uuid
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn

from genesis.cognition import process_memory_metrics
from genesis.cognitive_core import IndividualMemory, Observation
from genesis.shared_world import SharedWorld, WorldConfig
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
    sample_rng = random.Random(_derive_experiment_seed(seed, "e03a-training-sampling"))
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
    for phase in range(phases):
        start = phase * entity_count
        phase_train_entities = training_entities_by_phase[phase]
        phase_holdout_entities = held_out_entities_by_phase[phase]
        new = [start + entity for entity in phase_train_entities]
        held_out = [start + entity for entity in phase_holdout_entities]
        batch_size = min(8, len(new))
        external.update({index: int(targets[index]) for index in new})
        seen.extend(new)
        training_started = time.perf_counter()
        for _ in range(updates_per_phase):
            sample = sample_rng.sample(new, batch_size)
            sequential_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(sequential(features[sample]), targets[sample])
            cast(Any, loss).backward()
            sequential_optimizer.step()
        capacity = min(replay_capacity, pair_count - 1)
        phase_replay = (replay + new)[-capacity:]
        replay = phase_replay
        for _ in range(updates_per_phase):
            sample = sample_rng.sample(replay, batch_size)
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
            sequential_generalization = sequential(features[held_out]).argmax(dim=1).tolist()
            replay_generalization = replay_model(features[held_out]).argmax(dim=1).tolist()
            frozen_generalization = frozen(features[held_out]).argmax(dim=1).tolist()
            prior = [index for index in seen if index not in new]
            sequential_retained = (
                sequential(features[prior]).argmax(dim=1).tolist() if prior else []
            )
            replay_retained = replay_model(features[prior]).argmax(dim=1).tolist() if prior else []
            sequential_acquired = sequential(features[new]).argmax(dim=1).tolist()
            replay_acquired = replay_model(features[new]).argmax(dim=1).tolist()
        inference_seconds = time.perf_counter() - inference_started
        memory_started = time.perf_counter()
        external_prediction = [external.get(index) for index in seen]
        hybrid_seen_prediction = [external.get(index) for index in seen]
        hybrid_holdout_prediction = replay_model(features[held_out]).argmax(dim=1).tolist()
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
            a == int(targets[i]) for i, a in zip(held_out, sequential_generalization, strict=True)
        ) / len(held_out)
        replay_gen = sum(
            a == int(targets[i]) for i, a in zip(held_out, replay_generalization, strict=True)
        ) / len(held_out)
        frozen_gen = sum(
            a == int(targets[i]) for i, a in zip(held_out, frozen_generalization, strict=True)
        ) / len(held_out)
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
                "held_out_facts": len(held_out),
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
                "external_memory_generalization_accuracy": 0.0,
                "hybrid_accuracy": sum(
                    prediction == int(targets[index])
                    for index, prediction in zip(seen, hybrid_seen_prediction, strict=True)
                )
                / len(seen),
                "hybrid_generalization_accuracy": sum(
                    prediction == int(targets[index])
                    for index, prediction in zip(held_out, hybrid_holdout_prediction, strict=True)
                )
                / len(held_out),
                "hybrid_memory_hits": len(seen),
                "hybrid_neural_fallbacks": len(held_out),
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
        "holdout_mode": "compositional_pair_holdout",
        "training_fact_count": sum(len(items) for items in training_entities_by_phase.values()),
        "held_out_pair_count": sum(len(items) for items in held_out_entities_by_phase.values()),
        "target_rule_name": rule_name,
        "note": "procedural compositional relation rule; no emergent behavior claim",
    }
    result = {
        "hypothesis": "external or hybrid memory may retain sequentially acquired exact relations",
        "rule_name": rule_name,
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


def run_e03b_world(
    seed: int, condition: str, steps: int = 24, persist: bool = True
) -> dict[str, Any]:
    """Run an E03B condition through the shared cognitive world."""
    conditions = {
        "learned_silent",
        "learned_autonomous",
        "predefined_reference",
        "content_truthful",
        "content_randomized",
        "oracle",
    }
    if seed < 0 or steps < 8 or condition not in conditions:
        raise ValueError("invalid integrated E03B seed, condition, or horizon")
    started = time.perf_counter()
    cpu_started = time.process_time()
    nodes = tuple(f"node-{index}" for index in range(6))
    agent_ids = tuple(f"agent-{index}" for index in range(4))
    config = WorldConfig(
        seed=seed,
        nodes=nodes,
        agent_ids=agent_ids,
        starting_nodes=("node-0", "node-1", "node-3", "node-5"),
        resource_sites=(("resource-0", "node-1", 3),),
        max_steps=steps,
        communication_enabled=condition
        not in {"learned_silent", "oracle", "content_truthful", "content_randomized"},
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
    policy_factory = (
        (lambda _agent_id, _config: _ReferencePolicy())
        if condition == "predefined_reference"
        else None
    )
    world = SharedWorld(
        config, run_id=f"e03b-{condition}-seed-{seed}", policy_factory=policy_factory
    )
    relocation_step = max(4, steps // 3)
    scenario = {
        "scenario_seed": seed,
        "initial_resource": ["node-1", 3],
        "relocation_step": relocation_step,
        "relocation_target": "node-4",
        "initial_positions": dict(zip(agent_ids, config.starting_nodes, strict=True)),
        "config": asdict(config),
    }
    scheduled_content_action: tuple[str, str, Observation] | None = None
    for _ in range(steps):
        if world.step_index == scenario["relocation_step"]:
            world.relocate_resource("resource-0", str(scenario["relocation_target"]), units=3)
        if condition == "oracle":
            # Privileged upper-bound action control, separate from policy inputs.
            target = str(world.resource_state["resource-0"]["node"])
            oracle_actions: dict[str, AgentAction] = {}
            for agent_id, agent in world.agents.items():
                if agent.node == target and int(world.resource_state["resource-0"]["units"]) > 0:
                    oracle_actions[agent_id] = AgentAction("collect", "resource-0")
                else:
                    current = nodes.index(agent.node)
                    dest = nodes.index(target)
                    delta = (dest - current) % len(nodes)
                    oracle_actions[agent_id] = AgentAction(
                        "move-right" if delta <= len(nodes) // 2 else "move-left"
                    )
            world.step(oracle_actions)
        else:
            forced_actions = None
            if scheduled_content_action is not None:
                sender, receiver, fact = scheduled_content_action
                forced_actions = {sender: AgentAction("communicate", receiver, fact)}
                scheduled_content_action = None
            world.step(forced_actions)
            if (
                condition in {"content_truthful", "content_randomized"}
                and world.step_index == relocation_step + 1
            ):
                target = str(scenario["relocation_target"])
                for sender in config.agent_ids:
                    direct = [
                        item
                        for item, active in world.agents[sender].memory.current_entries(
                            world.step_index
                        )
                        if active
                        and item.subject == "resource-0"
                        and item.relation == "located_at"
                        and item.value == target
                        and item.direct
                    ]
                    if direct:
                        receiver = next(item for item in config.agent_ids if item != sender)
                        scheduled_content_action = (sender, receiver, direct[0])
                        break
    actions = [event for event in world.events if event.get("type") == "action"]
    messages = [event for event in world.events if event.get("type") == "message_sent"]
    metrics = {
        "condition": condition,
        "steps": steps,
        "resource_collected": sum(
            bool(event.get("success")) and event.get("action") == "collect" for event in actions
        ),
        "message_count": len(messages),
        "communication_rate_per_agent_step": len(messages) / (steps * len(agent_ids)),
        "energy_remaining": {key: agent.energy for key, agent in world.agents.items()},
        "resource_remaining": int(world.resource_state["resource-0"]["units"]),
        "agent_positions": {key: agent.node for key, agent in world.agents.items()},
        "information_state_sizes": {
            key: len(agent.memory.semantic) for key, agent in world.agents.items()
        },
        "message_payload_bytes": sum(
            len(json.dumps(item["payload"]).encode("utf-8")) for item in messages
        ),
        "information_influenced_navigation_count": sum(
            event.get("action") == "navigate" and event.get("knowledge_sender") is not None
            for event in actions
        ),
    }
    result: dict[str, Any] = {
        "condition": condition,
        "agents": len(agent_ids),
        "agent_ids": list(agent_ids),
        "config": asdict(config),
        "initial_agent_nodes": scenario["initial_positions"],
        "initial_resource_location": "node-1",
        "resource_location": scenario["relocation_target"],
        "resource_capacity_total": 3,
        "hypothesis": (
            "individual memory and authorized communication may affect resource access "
            "after relocation"
        ),
        "scenario": scenario,
        "metrics": metrics,
        "events": world.events,
        "controls": sorted(conditions),
        "control_definition": {
            "predefined_reference": (
                "fixed local-observation rule: collect, navigate, communicate, then move"
            ),
            "oracle": (
                "privileged external action controller knows current resource location; "
                "no receiver sensor access"
            ),
            "content_randomized": (
                "channel replaces location content using the independent channel RNG"
            ),
        },
        "interpretation_limit": (
            "condition labels identify configured interventions; no emergent behavior claim"
        ),
    }
    if persist:
        artifact = _write_run(
            "goal-03",
            "e03b-integrated",
            seed,
            {"condition": condition, "steps": steps, "scenario": scenario},
            result,
            started,
            f"e03b-{condition}-{seed}-{uuid.uuid4().hex[:8]}",
            cpu_started,
        )
        result["artifact"] = str(artifact)
    return result


# Kept as an explicit compatibility alias for tests and historical reproductions.
run_e03b = run_e03b_legacy
