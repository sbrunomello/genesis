from __future__ import annotations

import json
from copy import deepcopy

import pytest

from genesis.cognitive_core import IndividualMemory, Observation
from genesis.shared_world import SharedWorld, WorldConfig
from genesis.tabular_policy import TabularQPolicy
from genesis.world_contracts import AgentAction


def _agent2_action(world: SharedWorld, step: int) -> str:
    return next(
        event["action"]
        for event in world.events
        if event.get("type") == "action"
        and event.get("agent") == "agent-2"
        and event.get("step") == step
    )


def _assert_ordered_state_equal(first: SharedWorld, second: SharedWorld) -> None:
    assert first.to_document() == second.to_document()
    assert list(first.resource_state.items()) == list(second.resource_state.items())
    assert list(first.agents) == list(second.agents)
    assert list(first._pending_messages) == list(second._pending_messages)
    assert list(first._pending_transitions.items()) == list(second._pending_transitions.items())
    for agent_id in first.config.agent_ids:
        left, right = first.agents[agent_id], second.agents[agent_id]
        assert list(left.q_values.items()) == list(right.q_values.items())
        assert list(left.inventory.items()) == list(right.inventory.items())
        assert list(left.memory.semantic.items()) == list(right.memory.semantic.items())
        assert list(left.memory.contradictions.items()) == list(right.memory.contradictions.items())
        assert left.memory.episodes == right.memory.episodes
        assert left.experiences == right.experiences
        assert left.policy.decision_count == right.policy.decision_count
        assert left.policy.learned_q_decision_count == right.policy.learned_q_decision_count
        assert left.policy.learned_q_state_visits == right.policy.learned_q_state_visits
        assert left.policy.learned_q_state_keys == right.policy.learned_q_state_keys


def test_seed8_snapshot_resume_preserves_eviction_order_and_trajectory(tmp_path) -> None:
    config = WorldConfig(seed=8, max_steps=20, max_q_entries=2, max_memory_facts=2)
    uninterrupted = SharedWorld(config, run_id="seed8-persistence")
    for _ in range(6):
        uninterrupted.step()

    snapshot = uninterrupted.save_snapshot(tmp_path / "seed8.json")
    resumed = SharedWorld.load_snapshot(snapshot)
    uninterrupted.step()
    resumed.step()

    assert _agent2_action(uninterrupted, 6) == "move-right"
    assert _agent2_action(resumed, 6) == "move-right"
    for _ in range(4):
        uninterrupted.step()
        resumed.step()
    _assert_ordered_state_equal(uninterrupted, resumed)


@pytest.mark.integration
@pytest.mark.parametrize("seed", range(1, 11))
@pytest.mark.parametrize("capacity", (1, 2))
def test_repeated_snapshot_cycles_preserve_order_at_tight_limits(tmp_path, seed, capacity) -> None:
    config = WorldConfig(
        seed=seed,
        max_steps=14,
        max_q_entries=capacity,
        max_memory_facts=capacity,
        max_contradictions_per_fact=capacity,
        max_policy_experiences=capacity,
    )
    uninterrupted = SharedWorld(config, run_id=f"bounded-{seed}-{capacity}")
    for candidate in (uninterrupted,):
        for agent_id, agent in candidate.agents.items():
            for index in range(capacity):
                agent.memory.observe(
                    Observation(
                        "test:seeded",
                        f"seed-{seed}-{agent_id}-old-{index}",
                        "located_at",
                        "node-0",
                    )
                )
    initial = uninterrupted.save_snapshot(tmp_path / f"seed-{seed}-cap-{capacity}-step-0.json")
    resumed = SharedWorld.load_snapshot(initial)

    for step in range(14):
        uninterrupted.step()
        resumed.step()
        _assert_ordered_state_equal(uninterrupted, resumed)
        if step == 0:
            assert not any(
                key[0] == f"seed-{seed}-agent-1-old-0"
                for key in uninterrupted.agents["agent-1"].memory.semantic
            )
        if step in {0, 2, 5, 8, 11}:
            path = resumed.save_snapshot(
                tmp_path / f"seed-{seed}-cap-{capacity}-step-{step + 1}.json"
            )
            resumed = SharedWorld.load_snapshot(path)


def test_snapshot_restores_policy_instrumentation_and_pending_state(tmp_path) -> None:
    world = SharedWorld(WorldConfig(seed=19, exploration_rate=0.4), run_id="counter-resume")
    fact = Observation("sensor:local", "resource-remote", "located_at", "node-3")
    world.agents["agent-0"].memory.observe(fact)
    world.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    before = deepcopy(world.to_document())
    expected_counters = {
        agent_id: (
            agent.policy.decision_count,
            agent.policy.learned_q_decision_count,
            set(agent.policy.learned_q_state_visits),
            set(agent.policy.learned_q_state_keys),
        )
        for agent_id, agent in world.agents.items()
    }

    snapshot = world.save_snapshot(tmp_path / "counters.json")
    restored = SharedWorld.load_snapshot(snapshot)

    assert restored.to_document() == before
    for agent_id, agent in restored.agents.items():
        assert (
            agent.policy.decision_count,
            agent.policy.learned_q_decision_count,
            agent.policy.learned_q_state_visits,
            agent.policy.learned_q_state_keys,
        ) == expected_counters[agent_id]
    assert restored._pending_messages == world._pending_messages
    assert list(restored._pending_transitions.items()) == list(world._pending_transitions.items())


def test_v4_snapshot_loads_legacy_state_without_claiming_lost_order() -> None:
    world = SharedWorld(WorldConfig(seed=8, max_q_entries=2, max_memory_facts=2))
    for _ in range(6):
        world.step()
    document = deepcopy(world.to_document())
    document["format_version"] = 4
    document.pop("resource_order")
    document.pop("agent_order")
    document.pop("pending_transition_order")
    document["rng_states"].pop("policy_order")
    for raw_agent in document["agents"].values():
        raw_agent.pop("inventory_order")
        raw_agent["policy"].pop("q_value_entries")
        raw_agent["policy"].pop("decision_count")
        raw_agent["policy"].pop("learned_q_decision_count")
        raw_agent["policy"].pop("learned_q_state_visits")
        raw_agent["policy"].pop("learned_q_state_keys")
        raw_agent["memory"].pop("contradiction_order")

    loaded = SharedWorld.from_document(json.loads(json.dumps(document, sort_keys=True)))

    assert loaded.run_id == world.run_id
    assert loaded.step_index == world.step_index
    for agent_id in world.config.agent_ids:
        assert loaded.agents[agent_id].q_values == world.agents[agent_id].q_values
        assert loaded.agents[agent_id].policy.decision_count == 0
        assert loaded.agents[agent_id].policy.learned_q_decision_count == 0


def test_policy_state_transfer_resets_run_instrumentation_but_keeps_learned_states() -> None:
    policy = TabularQPolicy(0.25, 0.9, 0.0)
    policy.q_values.update((("state-a|wait||", 1.0), ("state-b|move-right||", 2.0)))
    policy.experiences.extend(
        [
            {"observation_state": "state-a", "action": "wait||"},
            {"observation_state": "state-b", "action": "move-right||"},
        ]
    )
    policy.learned_q_state_keys = {"state-a", "state-b"}
    policy.learned_q_state_visits = {"state-a"}
    policy.decision_count = 7
    policy.learned_q_decision_count = 2

    transfer = policy.export_learned_state()
    evaluated = TabularQPolicy(0.25, 0.9, 0.0)
    evaluated.load_learned_state(transfer)

    assert evaluated.q_values == policy.q_values
    assert evaluated.q_values is not policy.q_values
    assert evaluated.experiences == []
    assert evaluated.learned_q_state_keys == {"state-a", "state-b"}
    assert evaluated.learned_q_state_visits == set()
    assert evaluated.decision_count == 0
    assert evaluated.learned_q_decision_count == 0


def test_memory_rollback_restores_semantic_and_contradiction_insertion_order() -> None:
    memory = IndividualMemory("owner", max_semantic_facts=2, max_contradictions_per_fact=2)
    memory.observe(Observation("sensor", "a", "located_at", "node-1", observed_step=1))
    memory.observe(Observation("sensor", "b", "located_at", "node-2", observed_step=1))
    memory.observe(Observation("sensor", "a", "located_at", "node-3", observed_step=2))
    memory.observe(Observation("sensor", "b", "located_at", "node-4", observed_step=2))
    semantic_before = list(memory.semantic.items())
    contradictions_before = list(memory.contradictions.items())

    memory.begin_transaction()
    memory.observe(Observation("sensor", "c", "located_at", "node-5", observed_step=3))
    assert list(memory.semantic) == [("b", "located_at"), ("c", "located_at")]
    assert list(memory.contradictions) == [("b", "located_at")]
    memory.rollback_transaction()

    assert list(memory.semantic.items()) == semantic_before
    assert list(memory.contradictions.items()) == contradictions_before


def test_snapshot_json_order_metadata_survives_sorted_json_encoding() -> None:
    world = SharedWorld(WorldConfig(seed=8, max_q_entries=2, max_memory_facts=2))
    for _ in range(6):
        world.step()
    document = json.loads(json.dumps(world.to_document(), sort_keys=True))
    restored = SharedWorld.from_document(document)
    _assert_ordered_state_equal(world, restored)


def test_version5_rejects_missing_order_metadata() -> None:
    world = SharedWorld(WorldConfig(seed=8, max_q_entries=2, max_memory_facts=2))
    document = deepcopy(world.to_document())
    document.pop("agent_order")

    with pytest.raises(ValueError, match="missing explicit world order metadata"):
        SharedWorld.from_document(document)


@pytest.mark.parametrize(
    "failure_point",
    ("memory", "learning", "q_eviction", "action_selection", "resolution", "before_commit"),
)
def test_round_failures_restore_all_state_order_and_retry_matches_reference(
    monkeypatch, failure_point
) -> None:
    config = WorldConfig(
        seed=8,
        max_steps=20,
        max_q_entries=2,
        max_policy_experiences=2,
        max_memory_facts=2,
        max_memory_episodes=3,
        max_contradictions_per_fact=2,
        message_content_intervention=(
            "randomized" if failure_point == "resolution" else "truthful"
        ),
    )
    world = SharedWorld(config, run_id=f"failure-{failure_point}")
    reference = SharedWorld(config, run_id=f"failure-{failure_point}")

    if failure_point == "memory":
        fact = Observation("sensor:local", "remote", "located_at", "node-3")
        for candidate in (world, reference):
            candidate.agents["agent-0"].memory.observe(fact)
            candidate.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    elif failure_point == "learning":
        world.step()
        reference.step()
    elif failure_point == "q_eviction":
        for candidate in (world, reference):
            agent = candidate.agents["agent-0"]
            agent.policy.q_values.clear()
            agent.policy.q_values.update((("oldest", 1.0), ("newest", 2.0)))
            candidate._pending_transitions["agent-0"] = (
                candidate.sensor_view("agent-0"),
                AgentAction("wait"),
                1.0,
            )
    else:
        for _ in range(6):
            world.step()
            reference.step()
        if failure_point == "resolution":
            fact = Observation("sensor:local", "remote", "located_at", "node-3")
            world.agents["agent-1"].memory.observe(fact)
            reference.agents["agent-1"].memory.observe(fact)

    before = deepcopy(world.to_document())
    actions = None
    if failure_point == "resolution":
        actions = {
            "agent-0": AgentAction("move-right"),
            "agent-1": AgentAction("communicate", "agent-2", fact),
            "agent-2": AgentAction("wait"),
            "agent-3": AgentAction("wait"),
        }

    with monkeypatch.context() as patcher:
        if failure_point == "memory":
            original = IndividualMemory.observe

            def fail_during_memory(memory, item, at_step=None):
                result = original(memory, item, at_step)
                if memory.owner_id == "agent-1" and item.source.startswith("message:"):
                    raise RuntimeError("injected during memory update")
                return result

            patcher.setattr(IndividualMemory, "observe", fail_during_memory)
        elif failure_point in {"learning", "q_eviction"}:
            original = TabularQPolicy.learn

            def fail_during_learning(policy, observation, action, reward, next_observation, step):
                before_keys = list(policy.q_values)
                result = original(policy, observation, action, reward, next_observation, step)
                if failure_point == "learning" and policy is world.agents["agent-0"].policy:
                    raise RuntimeError("injected during learning")
                if failure_point == "q_eviction" and policy is world.agents["agent-0"].policy:
                    assert "oldest" in before_keys and "oldest" not in policy.q_values
                    raise RuntimeError("injected after Q eviction")
                return result

            patcher.setattr(TabularQPolicy, "learn", fail_during_learning)
        elif failure_point == "action_selection":
            original = world._validate_action_map

            def fail_after_selection(action_map, controlled_communication, preflight):
                if not preflight:
                    raise RuntimeError("injected after action selection")
                return original(action_map, controlled_communication, preflight)

            patcher.setattr(world, "_validate_action_map", fail_after_selection)
        elif failure_point == "resolution":
            original = world._intervene_on_payload

            def fail_during_resolution(item):
                original(item)
                raise RuntimeError("injected during action resolution")

            patcher.setattr(world, "_intervene_on_payload", fail_during_resolution)
        elif failure_point == "before_commit":
            original = SharedWorld._step_once

            def fail_before_commit(candidate, *args, **kwargs):
                result = original(candidate, *args, **kwargs)
                if candidate is world:
                    raise RuntimeError("injected before transaction commit")
                return result

            patcher.setattr(SharedWorld, "_step_once", fail_before_commit)

        with pytest.raises(RuntimeError, match="injected"):
            world.step(actions)

    assert world.to_document() == before
    _assert_ordered_state_equal(world, reference)
    world.step()
    reference.step()
    _assert_ordered_state_equal(world, reference)
