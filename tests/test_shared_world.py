from __future__ import annotations

import json
import sys

import pytest

from genesis.cognitive_core import Observation
from genesis.e03_cli import _normalize_world_document, main
from genesis.shared_world import AgentAction, SharedWorld, WorldConfig
from genesis.tabular_policy import TabularQPolicy


def test_sensor_contract_exposes_only_resources_at_observer_node() -> None:
    world = SharedWorld(WorldConfig(seed=3))

    assert world.sensor_view("agent-0").visible_resources == ()
    observed = world.sensor_view("agent-1")
    assert [(item.resource_id, item.units) for item in observed.visible_resources] == [
        ("resource-0", 2)
    ]
    assert not hasattr(observed, "resource_state")


def test_policy_state_is_independent_of_map_specific_node_names() -> None:
    first = SharedWorld(WorldConfig(seed=3))
    second = SharedWorld(
        WorldConfig(
            seed=3,
            nodes=("north", "east", "south", "west"),
            starting_nodes=("north", "east", "south", "west"),
            resource_sites=(("resource-0", "east", 2),),
        )
    )

    first_state = TabularQPolicy.state_key(first.sensor_view("agent-1"))
    second_state = TabularQPolicy.state_key(second.sensor_view("agent-1"))
    assert first_state == second_state


def test_world_delegates_action_and_learning_to_injected_policy() -> None:
    class RecordingPolicy:
        def __init__(self) -> None:
            self.actions = 0
            self.updates = 0

        def act(self, observation, rng):
            self.actions += 1
            return AgentAction("wait")

        def learn(self, observation, action, reward, next_observation, step):
            self.updates += 1

        def to_document(self):
            return {"type": "recording"}

    policies = {}

    def make_policy(agent_id, _config):
        policies[agent_id] = RecordingPolicy()
        return policies[agent_id]

    world = SharedWorld(WorldConfig(seed=5), policy_factory=make_policy)
    world.step()
    assert all(policy.actions == 1 and policy.updates == 0 for policy in policies.values())
    world.step()

    assert all(policy.actions == 2 and policy.updates == 1 for policy in policies.values())


def test_simultaneous_collection_resolves_once_in_stable_agent_order() -> None:
    config = WorldConfig(
        seed=4,
        nodes=("node-0", "node-1", "node-2"),
        agent_ids=("agent-0", "agent-1", "agent-2", "agent-3"),
        resource_sites=(("resource-0", "node-1", 1),),
        exploration_rate=0.0,
    )
    world = SharedWorld(config)
    world.step(
        {
            "agent-0": AgentAction("move-right"),
            "agent-1": AgentAction("wait"),
            "agent-2": AgentAction("wait"),
            "agent-3": AgentAction("wait"),
        }
    )

    events = world.step(
        {
            "agent-0": AgentAction("collect", "resource-0"),
            "agent-1": AgentAction("collect", "resource-0"),
            "agent-2": AgentAction("wait"),
            "agent-3": AgentAction("wait"),
        }
    )

    collections = [
        event for event in events if event.get("type") == "action" and event["action"] == "collect"
    ]
    assert [(event["agent"], event["success"]) for event in collections] == [
        ("agent-0", True),
        ("agent-1", False),
    ]
    assert world.resource_state["resource-0"]["units"] == 0


def test_collect_then_use_restores_bounded_energy_without_regeneration() -> None:
    world = SharedWorld(
        WorldConfig(
            seed=14,
            initial_energy=5,
            energy_capacity=8,
            resource_sites=(("resource-0", "node-1", 1),),
            resource_energy_gain=4,
        )
    )
    world.step({"agent-1": AgentAction("collect", "resource-0")})
    assert world.agents["agent-1"].energy == 3
    assert world.agents["agent-1"].inventory["resource-0"] == 1
    assert world.resource_state["resource-0"]["units"] == 0
    world.step({"agent-1": AgentAction("use", "resource-0")})
    assert world.agents["agent-1"].energy == 7
    assert world.agents["agent-1"].inventory["resource-0"] == 0
    assert world.resource_state["resource-0"]["units"] == 0


def test_authorized_communication_updates_only_the_receiver_memory() -> None:
    world = SharedWorld(WorldConfig(seed=7))
    fact = Observation("sensor:local", "resource-remote", "located_at", "node-3")
    world.agents["agent-0"].memory.observe(fact)

    sent = world.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    assert any(event["type"] == "message_sent" for event in sent)
    assert world.agents["agent-1"].memory.query("resource-remote", "located_at") is None

    received = world.step()
    assert any(event["type"] == "message_received" for event in received)
    assert world.agents["agent-1"].memory.query("resource-remote", "located_at") == "node-3"
    assert world.agents["agent-0"].memory.episodes == [fact]


def test_snapshot_resume_preserves_rng_learning_and_future_events(tmp_path) -> None:
    config = WorldConfig(seed=19, exploration_rate=0.4)
    uninterrupted = SharedWorld(config)
    fact = Observation("sensor:local", "resource-remote", "located_at", "node-3")
    uninterrupted.agents["agent-0"].memory.observe(fact)
    uninterrupted.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    snapshot_path = tmp_path / "universe.json"
    uninterrupted.save_snapshot(snapshot_path)
    resumed = SharedWorld.load_snapshot(snapshot_path)

    for _ in range(5):
        uninterrupted.step()
        resumed.step()

    assert resumed.to_document() == uninterrupted.to_document()
    assert resumed.run_id == uninterrupted.run_id
    assert all(agent.experiences for agent in resumed.agents.values())
    assert all(agent.q_values for agent in resumed.agents.values())


def test_snapshot_verifies_integrity_and_refuses_overwrite(tmp_path) -> None:
    world = SharedWorld(WorldConfig(seed=2))
    path = world.save_snapshot(tmp_path / "world.json")
    with pytest.raises(FileExistsError):
        world.save_snapshot(path)

    document = json.loads(path.read_text(encoding="utf-8"))
    document["step_index"] = 8
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="hash"):
        SharedWorld.load_snapshot(path)


def test_world_view_model_uses_configured_start_state_and_live_event_log() -> None:
    world = SharedWorld(
        WorldConfig(seed=12, starting_nodes=("node-2", "node-0", "node-1", "node-3"))
    )
    view_model = _normalize_world_document(world.to_document())

    assert view_model["agent_ids"] == world.config.agent_ids
    assert view_model["initial_agent_nodes"]["agent-0"] == "node-2"
    assert view_model["initial_resource_location"] == "node-1"
    world.step()
    assert view_model["events"] is world.events
    assert len(view_model["events"]) == len(world.events)


def test_world_configuration_rejects_invalid_resource_and_limits() -> None:
    with pytest.raises(ValueError, match="resource location"):
        WorldConfig(seed=0, resource_sites=(("resource", "outside", 1),))
    with pytest.raises(ValueError, match="max_steps"):
        WorldConfig(seed=0, max_steps=100_001)


def test_world_rejects_event_limit_before_mutating_a_round() -> None:
    world = SharedWorld(WorldConfig(seed=0, max_event_records=1))
    before = world.to_document()
    with pytest.raises(RuntimeError, match="event retention"):
        world.step()
    assert world.to_document() == before


def test_v2_snapshot_configuration_migrates_to_explicit_communication_mode() -> None:
    world = SharedWorld(WorldConfig(seed=6, communication_enabled=False))
    document = world.to_document()
    document["format_version"] = 2
    document["config"].pop("communication_mode")
    document["config"]["communication_enabled"] = False
    document["config"].pop("max_policy_experiences")
    document["config"].pop("max_q_entries")
    document["config"].pop("max_inventory_units_per_resource")
    document["config"].pop("max_event_records")
    document.pop("pending_transitions")

    restored = SharedWorld.from_document(document)
    assert restored.config.communication_mode == "disabled"
    assert restored.step_index == world.step_index


@pytest.mark.integration
def test_cli_resume_keeps_run_identity_and_advances_existing_state(tmp_path, monkeypatch) -> None:
    first_path = tmp_path / "first.json"
    resumed_path = tmp_path / "resumed.json"
    monkeypatch.setattr(
        sys,
        "argv",
        ["genesis-e03", "world", "--seed", "13", "--steps", "2", "--output", str(first_path)],
    )
    main()
    original = SharedWorld.load_snapshot(first_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genesis-e03",
            "resume",
            str(first_path),
            "--steps",
            "3",
            "--output",
            str(resumed_path),
        ],
    )
    main()
    resumed = SharedWorld.load_snapshot(resumed_path)

    assert resumed.run_id == original.run_id
    assert resumed.step_index == original.step_index + 3
    assert len(resumed.events) > len(original.events)
