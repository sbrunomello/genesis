from __future__ import annotations

import hashlib
import random
from xml.etree import ElementTree

import pytest

from genesis.cli import _validate_checkpoint_tokenizer
from genesis.cognitive_core import IndividualMemory, Observation
from genesis.e03_cli import _reduce_world_events
from genesis.experiments_goal03 import run_e03a, run_e03b, run_e03b_world
from genesis.shared_world import SharedWorld, WorldConfig
from genesis.tabular_policy import TabularQPolicy
from genesis.tokenizer import ByteBPE
from genesis.world_contracts import AgentAction, WorldObservation
from scripts.plot_goal03_hardening import _render


def test_structured_memory_is_owner_scoped_and_validates_sources() -> None:
    alice = IndividualMemory("alice")
    bob = IndividualMemory("bob")
    fact = Observation("sensor", "stone", "color", "blue")
    alice.observe(fact)
    assert alice.query("stone", "color") == "blue"
    assert bob.query("stone", "color") is None
    with pytest.raises(ValueError):
        Observation("", "stone", "color", "blue")


def test_direct_newer_knowledge_survives_late_stale_message_and_keeps_history() -> None:
    receiver = IndividualMemory("receiver")
    receiver.observe(
        Observation(
            "sensor:local",
            "resource",
            "located_at",
            "node-b",
            observed_step=5,
            received_step=5,
            observer_id="receiver",
            direct=True,
            provenance=("receiver",),
            valid_until_step=10,
        )
    )
    receiver.receive(
        Observation(
            "sensor:local",
            "resource",
            "located_at",
            "node-a",
            observed_step=3,
            observer_id="sender",
            direct=True,
            provenance=("sender",),
            valid_until_step=8,
        ),
        "sender",
        received_step=7,
    )

    assert receiver.query("resource", "located_at", at_step=7) == "node-b"
    assert receiver.query("resource", "located_at", at_step=11) is None
    assert receiver.query("resource", "located_at", at_step=11, include_stale=True) == "node-b"
    assert len(receiver.episodes) == 2
    assert receiver.contradictions[("resource", "located_at")][0].value == "node-a"


def test_memory_round_trip_preserves_provenance_and_conflicting_evidence() -> None:
    memory = IndividualMemory("receiver")
    memory.observe(Observation("sensor", "r", "located_at", "node-a", observed_step=2))
    memory.receive(Observation("sensor", "r", "located_at", "node-b", observed_step=1), "sender", 4)

    restored = IndividualMemory.from_document(memory.to_document())
    assert restored.owner_id == "receiver"
    assert restored.query("r", "located_at") == "node-a"
    assert restored.episodes[1].received_step == 4
    assert restored.episodes[1].source_agent == "sender"
    assert restored.contradictions[("r", "located_at")][0].value == "node-b"


def test_event_reducer_hides_future_resource_exhaustion_and_position() -> None:
    config = {"agent_ids": ["a"], "initial_energy": 8}
    events = [
        {"step": 1, "type": "action", "agent": "a", "node": "node-1", "energy": 6},
        {"step": 2, "type": "resource_collected", "remaining": 0},
    ]
    before = _reduce_world_events(events, 1, config, {"a": "node-0"}, "node-1", 1)
    after = _reduce_world_events(events, 2, config, {"a": "node-0"}, "node-1", 1)
    assert before["agent_locations"]["a"] == "node-1"
    assert before["resource_units"] == 1
    assert after["resource_units"] == 0


def test_event_reducer_tracks_multiple_resources_regeneration_learning_and_messages() -> None:
    config = {
        "agent_ids": ["a"],
        "initial_energy": 8,
        "resource_sites": [("r1", "node-1", 1), ("r2", "node-2", 2)],
    }
    events = [
        {"step": 1, "type": "resource_collected", "resource": "r1", "remaining": 0},
        {"step": 1, "type": "resource_collection_batch", "resource": "r1", "remaining": 0},
        {
            "step": 2,
            "type": "resource_regenerated",
            "resource": "r1",
            "units": 2,
            "capacity_added": 2,
            "remaining": 2,
        },
        {
            "step": 2,
            "type": "learning_update",
            "agent": "a",
            "q_entries": 7,
            "experience_count": 12,
        },
        {"step": 3, "type": "message_sent", "sender": "a"},
        {"step": 3, "type": "message_received", "receiver": "a"},
        {
            "step": 4,
            "type": "environment_changed",
            "resource": "r2",
            "previous_node": "node-2",
            "node": "node-3",
            "units": 1,
            "capacity_added": 1,
            "discarded_units": 2,
        },
    ]

    before = _reduce_world_events(events, 6, config, {"a": "node-0"}, "node-1", 1)
    after = _reduce_world_events(events, len(events), config, {"a": "node-0"}, "node-1", 1)
    assert before["resources"]["r1"] == {
        "node": "node-1",
        "units": 2,
        "capacity_total": 3,
        "discarded": 0,
    }
    assert before["agent_q_entries"]["a"] == 7
    assert (before["messages_sent"], before["messages_received"]) == (1, 1)
    assert before["resources"]["r2"]["node"] == "node-2"
    assert after["resources"]["r2"]["node"] == "node-3"
    assert after["resources"]["r2"]["discarded"] == 2


def test_integrated_e03b_uses_shared_world_and_fixed_scenario(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = run_e03b_world(23, "content_truthful", steps=9)
    assert result["scenario"]["relocation_target"] in {"node-2", "node-3", "node-4"}
    assert result["training"]["scenario"]["scenario_seed"] == 23
    assert result["scenario"]["scenario_seed"] == result["evaluation_seed"]
    assert result["evaluation"]["metrics"]["messages_sent"] >= 0
    assert min(result["metrics"]["energy_remaining"].values()) >= 0
    assert (tmp_path / result["artifact"]).exists()


def test_content_intervention_pairs_keep_message_delivery_schedule(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    truthful = run_e03b_world(103, "content_truthful", steps=24, persist=False)
    randomized = run_e03b_world(103, "content_randomized", steps=24, persist=False)

    def deliveries(result):
        return [
            (item["step"], item["sender"], item["receiver"])
            for item in result["events"]
            if item["type"] == "message_sent"
        ]

    assert deliveries(truthful) == deliveries(randomized)


def test_e03b_frozen_controls_receive_no_q_updates(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    learned = run_e03b_world(37, "learned_silent", steps=10, persist=False)
    frozen = run_e03b_world(37, "frozen_silent", steps=10, persist=False)

    assert learned["training"]["metrics"]["learning_update_events"] > 0
    assert frozen["training"]["metrics"]["learning_update_events"] == 0
    assert all(value == 0 for value in frozen["evaluation"]["metrics"]["agent_q_entries"].values())
    assert frozen["evaluation"]["metrics"]["active_information_entries"] > 0


def test_e03b_learned_q_state_is_loaded_before_evaluation_decision(monkeypatch) -> None:
    import genesis.experiments_goal03 as experiments

    original_execute = experiments._execute_e03b_world
    observed: list[tuple[int, bool]] = []

    def inspect_before_first_decision(world, scenario, condition, steps):
        if world.config.exploration_rate == 0.0 and condition == "learned_silent":
            observed.append(
                (
                    sum(len(agent.q_values) for agent in world.agents.values()),
                    all(not agent.policy.learning_enabled for agent in world.agents.values()),
                )
            )
        original_execute(world, scenario, condition, steps)

    monkeypatch.setattr(experiments, "_execute_e03b_world", inspect_before_first_decision)
    result = run_e03b_world(101, "learned_silent", steps=24, persist=False)
    assert observed and observed[0][0] > 0 and observed[0][1]
    metrics = result["evaluation"]["metrics"]
    assert metrics["learned_q_state_decisions"] > 0
    assert metrics["learned_q_state_coverage"] > 0.0
    assert metrics["evaluation_exploration_rate"] == 0.0
    assert metrics["learning_update_events"] == 0


def test_tabular_policy_uses_loaded_preference_without_mutable_state_sharing() -> None:
    policy = TabularQPolicy(0.25, 0.9, 0.0, learning_enabled=False)
    observation = WorldObservation(
        observer_id="agent-0",
        step=0,
        node="node-0",
        neighbors=("node-3", "node-1"),
        energy=5,
        visible_resources=(),
    )
    state_key = policy.state_key(observation)
    expected = AgentAction("move-right")
    snapshot = {
        "q_values": {f"{state_key}|{policy.action_key(expected)}": 3.0},
        "experiences": [{"observation_state": state_key}],
    }
    policy.load_learned_state(snapshot)
    snapshot["q_values"].clear()
    assert policy.act(observation, random.Random(3)) == expected
    assert policy.learned_q_decision_count == 1
    assert policy.learned_q_state_visits == {state_key}
    assert policy.q_values and policy.learning_enabled is False


def test_checkpoint_tokenizer_validation_rejects_same_size_different_merges(tmp_path) -> None:
    first = ByteBPE([(97, 98)])
    second = ByteBPE([(98, 99)])
    path = tmp_path / "tokenizer.json"
    first.save(path)
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    second.save(path)
    assert first.vocab_size == second.vocab_size
    with pytest.raises(ValueError, match="SHA-256"):
        _validate_checkpoint_tokenizer(path, second, {"tokenizer_sha256": expected})


def test_goal03_plot_is_vector_and_keeps_accuracy_inputs() -> None:
    conditions = (
        "learned_silent",
        "frozen_silent",
        "learned_autonomous",
        "frozen_autonomous",
        "predefined_reference",
        "content_truthful",
        "content_randomized",
        "oracle",
    )
    summary = {
        "preregistered_seed_set": [101, 102],
        "e03a": {
            str(capacity): {
                "retention_accuracy": {"mean": 0.5, "sample_sd": 0.1},
                "generalization_accuracy": {"mean": 0.0, "sample_sd": 0.0},
            }
            for capacity in (6, 12, 24)
        },
        "e03b": {
            condition: {"resource_collected": {"mean": 2.0, "sample_sd": 0.5}}
            for condition in conditions
        },
    }
    svg, data = _render(summary)
    ElementTree.fromstring(svg)
    assert "<svg" in svg
    assert data["e03a_capacities"]["12"]["retention_mean"] == 0.5
    assert data["e03b_collection"]["oracle"]["mean"] == 2.0


def test_world_policy_input_is_local_and_snapshot_keeps_memory_provenance() -> None:
    world = SharedWorld(WorldConfig(seed=32))
    world.agents["agent-0"].memory.observe(
        Observation("sensor", "r", "located_at", "node-3", observer_id="agent-0")
    )
    observation = world.sensor_view("agent-0")
    assert any(item.observation.subject == "r" for item in observation.known_facts)
    assert not hasattr(observation, "resource_state")
    restored = SharedWorld.from_document(world.to_document())
    assert restored.agents["agent-0"].memory.semantic[("r", "located_at")].observer_id == "agent-0"


def test_e03a_is_bounded_and_records_distinct_control_groups(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = run_e03a(seed=4, phases=2, facts_per_phase=3, updates_per_phase=2)
    assert result["groups"] == [
        "frozen",
        "sequential_neural",
        "neural_replay",
        "external_memory",
        "hybrid",
    ]
    assert len(result["phase_metrics"]) == 2
    assert result["phase_metrics"][-1]["held_out_facts"] > 0
    assert 0.0 <= result["phase_metrics"][-1]["replay_generalization_accuracy"] <= 1.0
    assert result["phase_metrics"][-1]["replay_retention_accuracy"] is not None
    assert (tmp_path / result["artifact"]).exists()


def test_e03a_replay_capacity_smaller_than_batch_uses_replacement(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = run_e03a(seed=5, phases=3, facts_per_phase=8, updates_per_phase=2, replay_capacity=1)
    assert result["config"]["replay_capacity"] == 1
    assert all(row["cumulative_examples_processed"] > 0 for row in result["phase_metrics"])
    assert all(
        row["held_out_facts"] >= row["new_held_out_facts"] for row in result["phase_metrics"]
    )


def test_e03a_supports_multiple_explicit_procedural_rules(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for rule_name in ("linear_shift", "scaled_shift", "xor_shift"):
        result = run_e03a(
            seed=8, phases=2, facts_per_phase=4, updates_per_phase=1, rule_name=rule_name
        )
        assert result["rule_name"] == rule_name
        assert (tmp_path / result["artifact"]).exists()
    with pytest.raises(ValueError, match="E03A"):
        run_e03a(seed=8, phases=2, facts_per_phase=4, updates_per_phase=1, rule_name="unknown")


@pytest.mark.parametrize(
    "condition,per_phase,owners,messages",
    [("silent", 1, 1, 0), ("random", 1, 1, 6), ("useful", 2, 4, 6), ("oracle", 2, 4, 0)],
)
def test_e03b_communication_intervention_changes_shared_access(
    tmp_path, monkeypatch, condition, per_phase, owners, messages
) -> None:
    monkeypatch.chdir(tmp_path)
    result = run_e03b(seed=5, agents=4, condition=condition, steps=4)
    assert result["initial_resource_collected"] == per_phase
    assert result["post_change_resource_collected"] == per_phase
    assert result["resource_collected"] == 2 * per_phase
    assert result["emergence_claim"] is False
    assert all(value >= 0 for value in result["energy_remaining"].values())
    assert result["resource_remaining"] == 2 - per_phase
    assert result["shared_knowledge_owners"] == owners
    assert result["message_count"] == messages
    assert result["initial_resource_location"] != result["resource_location"]
    assert result["environment_change_step"] > 0
    assert len(result["individuals"]) == 4
    assert all(
        "memories" in individual and "energy" in individual for individual in result["individuals"]
    )
    messages = [event for event in result["events"] if event["type"] == "message"]
    assert all({"subject", "relation", "value"} <= event["payload"].keys() for event in messages)


def test_e03b_persistence_refuses_overwrite(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "saved.json"
    run_e03b(seed=5, agents=2, condition="useful", steps=2, persist=output)
    with pytest.raises(FileExistsError):
        run_e03b(seed=5, agents=2, condition="useful", steps=2, persist=output)


def test_e03b_useful_message_changes_post_relocation_use(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    random_control = run_e03b(seed=11, agents=4, condition="random", steps=4)
    useful = run_e03b(seed=11, agents=4, condition="useful", steps=4)
    assert random_control["message_count"] == useful["message_count"] == 6
    assert random_control["message_payload_bytes"] == useful["message_payload_bytes"]
    assert random_control["post_change_information_owners"] == 1
    assert useful["post_change_information_owners"] == 4
    assert random_control["post_change_resource_collected"] == 1
    assert useful["post_change_resource_collected"] == 2
