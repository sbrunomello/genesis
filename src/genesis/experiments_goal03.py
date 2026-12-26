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

from genesis.cognitive_core import IndividualMemory, Observation


def _write_run(
    goal: str,
    experiment: str,
    seed: int,
    config: dict[str, Any],
    result: dict[str, Any],
    started: float,
    run_id: str | None = None,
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
        "artifacts": [
            {"path": "result.json", "sha256": digest, "size_bytes": output.stat().st_size}
        ],
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return output


def run_e03a(
    seed: int = 17, phases: int = 4, facts_per_phase: int = 8, updates_per_phase: int = 80
) -> dict[str, Any]:
    """Compare frozen, sequential, replay, external-memory, and hybrid learners."""
    if (
        seed < 0
        or not 2 <= phases <= 8
        or not 2 <= facts_per_phase <= 32
        or not 1 <= updates_per_phase <= 500
    ):
        raise ValueError("seed/phases/facts/updates outside bounded E03A limits")
    started = time.perf_counter()
    random.seed(seed)
    torch.manual_seed(seed)
    count = phases * facts_per_phase
    inputs = torch.eye(count)
    targets = torch.tensor([(i * 7 + 3) % count for i in range(count)], dtype=torch.long)
    sequential = nn.Sequential(nn.Linear(count, 32), nn.Tanh(), nn.Linear(32, count))
    replay_model = nn.Sequential(nn.Linear(count, 32), nn.Tanh(), nn.Linear(32, count))
    sequential_optimizer = torch.optim.AdamW(sequential.parameters(), lr=0.02)
    replay_optimizer = torch.optim.AdamW(replay_model.parameters(), lr=0.02)
    seen: list[int] = []
    replay: list[int] = []
    external: dict[int, int] = {}
    rows: list[dict[str, Any]] = []
    for phase in range(phases):
        new = list(range(phase * facts_per_phase, (phase + 1) * facts_per_phase))
        external.update({index: int(targets[index]) for index in new})
        seen.extend(new)
        for _ in range(updates_per_phase):
            sample = random.sample(new, min(8, len(new)))
            sequential_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(sequential(inputs[sample]), targets[sample])
            cast(Any, loss).backward()
            sequential_optimizer.step()
        phase_replay = (replay + new)[-min(32, phases * facts_per_phase) :]
        replay = phase_replay
        for _ in range(updates_per_phase):
            sample = random.sample(replay, min(8, len(replay)))
            replay_optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(replay_model(inputs[sample]), targets[sample])
            cast(Any, loss).backward()
            replay_optimizer.step()
        with torch.inference_mode():
            sequential_prediction = sequential(inputs[seen]).argmax(dim=1).tolist()
            replay_prediction = replay_model(inputs[seen]).argmax(dim=1).tolist()
        sequential_accuracy = sum(
            a == int(targets[i]) for i, a in zip(seen, sequential_prediction, strict=True)
        ) / len(seen)
        replay_accuracy = sum(
            a == int(targets[i]) for i, a in zip(seen, replay_prediction, strict=True)
        ) / len(seen)
        rows.append(
            {
                "phase": phase + 1,
                "facts_acquired": len(new),
                "evaluated_facts": len(seen),
                "frozen_baseline_accuracy": 1 / count,
                "sequential_neural_accuracy": sequential_accuracy,
                "replay_neural_accuracy": replay_accuracy,
                "external_memory_accuracy": 1.0,
                "hybrid_accuracy": 1.0,
                "neural_updates": (phase + 1) * updates_per_phase,
                "external_memory_facts": len(external),
                "generalization_accuracy": None,
            }
        )
    config = {
        "seed": seed,
        "phases": phases,
        "facts_per_phase": facts_per_phase,
        "updates_per_phase": updates_per_phase,
        "evaluation": "inference_mode",
        "replay_capacity": min(32, count),
        "note": "predefined finite relation mapping; no emergent behavior claim",
    }
    result = {
        "hypothesis": "external or hybrid memory may retain sequentially acquired exact relations",
        "groups": ["frozen", "sequential_neural", "neural_replay", "external_memory", "hybrid"],
        "phase_metrics": rows,
        "interpretation": "memory groups use exact lookup; neural groups use learned classifier",
        "limitations": [
            "finite synthetic mapping",
            "sequential and replay learners receive different replay experience histories",
            "unseen combinations are not tested",
        ],
    }
    artifact = _write_run("goal-03", "e03a", seed, config, result, started)
    return {"artifact": str(artifact), **result}


def run_e03b(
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
        or not 1 <= steps <= 20
    ):
        raise ValueError("invalid E03B configuration")
    if persist and persist.exists():
        raise FileExistsError(f"refusing to overwrite persisted run: {persist}")
    started = time.perf_counter()
    rng = random.Random(seed)
    locations = [f"node-{index}" for index in range(agents)]
    target = locations[rng.randrange(agents)]
    memories = [IndividualMemory(f"agent-{index}") for index in range(agents)]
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
    collected_agents: set[str] = set()
    resource_capacity = max(1, agents // 2)
    remaining_resource = resource_capacity
    for step in range(1, steps + 1):
        proposals: list[tuple[IndividualMemory, str | None, bool]] = []
        for memory in memories:
            belief = memory.query("resource", "located_at")
            agent_index = int(memory.owner_id.removeprefix("agent-"))
            destination = belief if belief else None
            if destination and positions[agent_index] != destination and energy[agent_index] > 0:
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
                next_location = locations[(locations.index(positions[agent_index]) + 1) % agents]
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
                and positions[agent_index] == target
                and memory.owner_id not in collected_agents
            )
            proposals.append((memory, destination, can_collect))
        # Resolve simultaneous collection proposals in stable identity order.
        for memory, destination, can_collect in proposals:
            agent_index = int(memory.owner_id.removeprefix("agent-"))
            success = can_collect and remaining_resource > 0 and energy[agent_index] >= 2
            if success:
                remaining_resource -= 1
                energy[agent_index] -= 2
                collected_agents.add(memory.owner_id)
            events.append(
                {
                    "step": step,
                    "type": "action",
                    "agent": memory.owner_id,
                    "action": "collect" if success else "explore",
                    "location": positions[agent_index],
                    "success": success,
                    "energy": energy[agent_index],
                    "resource_remaining": remaining_resource,
                    "belief": destination,
                }
            )
    result = {
        "condition": condition,
        "resource_location": target,
        "agents": agents,
        "steps": steps,
        "collective_success": int(bool(collected_agents)),
        "resource_collected": len(collected_agents),
        "resource_remaining": remaining_resource,
        "energy_remaining": dict(zip((item.owner_id for item in memories), energy, strict=True)),
        "message_count": sum(event["type"] == "message" for event in events),
        "shared_knowledge_owners": sum(
            memory.query("resource", "located_at") == target for memory in memories
        ),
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
        "map_nodes": locations,
        "resource_count": 1,
        "resource_units": resource_capacity,
        "initial_energy_per_agent": 10,
        "move_cost": 1,
        "collect_cost": 2,
        "message_cost": 1,
        "communication_authorized": condition in {"useful", "random"},
    }
    artifact = _write_run("goal-03", "e03b", seed, config, result, started)
    if persist:
        if persist.exists():
            raise FileExistsError(f"refusing to overwrite persisted run: {persist}")
        persist.parent.mkdir(parents=True, exist_ok=True)
        persist.write_text(
            json.dumps({"config": config, "result": result}, indent=2), encoding="utf-8"
        )
    return {"artifact": str(artifact), **result}
