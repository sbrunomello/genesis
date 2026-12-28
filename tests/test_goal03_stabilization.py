from __future__ import annotations

import random
from copy import deepcopy
from dataclasses import replace

import pytest

from genesis.cognitive_core import IndividualMemory, Observation
from genesis.shared_world import AgentAction, SharedWorld, WorldConfig
from genesis.tabular_policy import TabularQPolicy
from genesis.world_contracts import VisibleResource


def test_zero_energy_policy_can_select_consumable_inventory_action() -> None:
    policy = TabularQPolicy(0.2, 0.9, 0.0)
    observation = SharedWorld(WorldConfig(seed=1)).sensor_view("agent-0")
    observation = replace(
        observation,
        energy=0,
        inventory=(VisibleResource("resource-0", 1),),
    )
    state = policy.state_key(observation)
    action = AgentAction("use", "resource-0")
    policy.q_values[f"{state}|{policy.action_key(action)}"] = 1.0

    assert policy.act(observation, random.Random(2)) == action


def test_world_recovers_from_zero_energy_by_consuming_inventory() -> None:
    world = SharedWorld(
        WorldConfig(
            seed=11,
            max_steps=2,
            initial_energy=2,
            energy_capacity=10,
            collection_cost=2,
            resource_energy_gain=5,
            resource_sites=(("resource-0", "node-1", 1),),
        )
    )
    world.step({"agent-1": AgentAction("collect", "resource-0")})
    agent = world.agents["agent-1"]
    assert agent.energy == 0 and agent.inventory["resource-0"] == 1
    observation = world.sensor_view("agent-1")
    use = AgentAction("use", "resource-0")
    agent.policy.q_values[
        f"{agent.policy.state_key(observation)}|{agent.policy.action_key(use)}"
    ] = 5.0

    world.step()

    assert agent.energy == 5
    assert agent.inventory["resource-0"] == 0


def test_transition_uses_next_decision_step_and_environment_observation() -> None:
    class RecordingPolicy:
        def __init__(self) -> None:
            self.transitions = []

        def act(self, observation, rng):
            return AgentAction("wait")

        def learn(self, observation, action, reward, next_observation, step):
            self.transitions.append((observation, next_observation, step))

        def to_document(self):
            return {"type": "recording"}

    policies = {}

    def factory(agent_id, _config):
        policies[agent_id] = RecordingPolicy()
        return policies[agent_id]

    world = SharedWorld(
        WorldConfig(
            seed=3,
            starting_nodes=("node-0", "node-1", "node-2", "node-3"),
            resource_sites=(("resource-0", "node-2", 1),),
        ),
        policy_factory=factory,
    )
    world.step()
    assert policies["agent-0"].transitions == []
    world.relocate_resource("resource-0", "node-0")
    world.step()

    previous, following, learned_at = policies["agent-0"].transitions[0]
    assert (previous.step, following.step, learned_at) == (0, 1, 1)
    assert any(fact.observation.value == "node-0" for fact in following.known_facts)


def test_expired_indirect_evidence_does_not_hide_valid_direct_evidence() -> None:
    memory = IndividualMemory("receiver")
    direct = Observation(
        "sensor:local",
        "resource",
        "located_at",
        "node-1",
        observed_step=5,
        received_step=5,
        observer_id="receiver",
        direct=True,
        valid_until_step=20,
    )
    stale = Observation(
        "message:received",
        "resource",
        "located_at",
        "node-3",
        observed_step=10,
        received_step=11,
        observer_id="receiver",
        source_agent="sender",
        direct=False,
        provenance=("sender",),
        valid_until_step=10,
    )
    memory.observe(direct, at_step=5)
    memory.receive(stale, "sender", received_step=11)

    assert memory.query("resource", "located_at", at_step=11) == "node-1"
    assert len(memory.episodes) == 2
    assert memory.contradictions[("resource", "located_at")][0].value == "node-3"


def test_agent_memory_caps_facts_and_contradictions_but_keeps_recent_history() -> None:
    memory = IndividualMemory(
        "agent", max_episodes=8, max_semantic_facts=2, max_contradictions_per_fact=2
    )
    for index, value in enumerate(("a", "b", "c", "d")):
        memory.observe(
            Observation("sensor", "resource", "located_at", value, observed_step=index), index
        )
    assert len(memory.semantic) == 1
    assert len(memory.contradictions[("resource", "located_at")]) == 2
    assert len(memory.episodes) == 4


def test_memory_transaction_restores_evicted_semantics_and_contradictions() -> None:
    memory = IndividualMemory(
        "agent", max_episodes=1, max_semantic_facts=1, max_contradictions_per_fact=1
    )
    original = Observation("sensor", "resource", "located_at", "node-1", observed_step=0)
    memory.observe(original, at_step=0)
    memory.begin_transaction()
    memory.observe(
        Observation("sensor", "resource", "located_at", "node-2", observed_step=1),
        at_step=1,
    )
    memory.observe(Observation("sensor", "other", "located_at", "node-3"), at_step=2)

    memory.rollback_transaction()

    assert memory.semantic == {("resource", "located_at"): original}
    assert memory.contradictions == {}
    assert memory.episodes == [original]


def test_navigation_provenance_comes_from_owner_memory() -> None:
    world = SharedWorld(WorldConfig(seed=2))
    trusted = Observation(
        "sensor:local",
        "remote",
        "located_at",
        "node-3",
        observer_id="agent-0",
        received_step=0,
        direct=True,
        provenance=("agent-0",),
        valid_until_step=10,
    )
    forged = Observation(
        "forged",
        "remote",
        "located_at",
        "node-3",
        observer_id="intruder",
        source_agent="agent-9",
        direct=False,
        provenance=("agent-9",),
    )
    world.agents["agent-0"].memory.observe(trusted, at_step=0)

    events = world.step({"agent-0": AgentAction("navigate", "node-3", forged)})
    action = next(
        event for event in events if event.get("agent") == "agent-0" and event["type"] == "action"
    )
    assert action["knowledge_source"] == "sensor:local"
    assert action["knowledge_sender"] is None
    assert action["knowledge_provenance"] == ["agent-0"]


def test_navigation_rejects_false_claim_owned_only_by_another_agent() -> None:
    world = SharedWorld(WorldConfig(seed=21))
    false_claim = Observation(
        "message:received",
        "remote",
        "located_at",
        "node-3",
        observer_id="agent-1",
        source_agent="agent-1",
        direct=False,
        provenance=("agent-1",),
    )
    world.agents["agent-1"].memory.observe(false_claim)
    before = deepcopy(world.to_document())

    with pytest.raises(ValueError, match="owner-scoped"):
        world.step({"agent-0": AgentAction("navigate", "node-3", false_claim)})

    assert world.to_document() == before


def test_disabled_communication_is_rejected_and_controlled_mode_is_explicit() -> None:
    fact = Observation("sensor", "remote", "located_at", "node-3")
    disabled = SharedWorld(WorldConfig(seed=3, communication_mode="disabled"))
    disabled.agents["agent-0"].memory.observe(fact)
    before = disabled.to_document()
    with pytest.raises(ValueError, match="disabled"):
        disabled.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    assert disabled.to_document() == before

    controlled = SharedWorld(WorldConfig(seed=3, communication_mode="controlled"))
    controlled.agents["agent-0"].memory.observe(fact)
    assert controlled.sensor_view("agent-0").authorized_recipients == ()
    with pytest.raises(ValueError, match="explicit intervention"):
        controlled.step({"agent-0": AgentAction("communicate", "agent-1", fact)})
    events = controlled.step(
        {"agent-0": AgentAction("communicate", "agent-1", fact)},
        controlled_communication=True,
    )
    message = next(event for event in events if event["type"] == "message_sent")
    assert message["communication_mode"] == "controlled_intervention"


def test_invalid_later_action_leaves_round_state_and_rngs_unchanged() -> None:
    world = SharedWorld(WorldConfig(seed=4))
    before = world.to_document()

    with pytest.raises(ValueError, match="unsupported action"):
        world.step(
            {
                "agent-0": AgentAction("move-right"),
                "agent-1": AgentAction("teleport"),
            }
        )

    assert world.to_document() == before


def test_internal_round_failure_rolls_back_all_mutable_state(monkeypatch) -> None:
    world = SharedWorld(
        WorldConfig(
            seed=22,
            communication_mode="controlled",
            message_content_intervention="randomized",
            max_memory_episodes=1,
            max_memory_facts=3,
            max_contradictions_per_fact=1,
            max_q_entries=1,
            max_policy_experiences=1,
        )
    )
    policy = world.agents["agent-0"].policy
    assert isinstance(policy, TabularQPolicy)
    policy.q_values["preexisting"] = 0.75
    policy.experiences.append({"step": 0, "action": "preexisting"})
    fact = Observation(
        "sensor:local",
        "shared-resource",
        "located_at",
        "node-3",
        observer_id="agent-0",
        direct=True,
    )
    world.agents["agent-0"].memory.observe(fact)
    world.step(
        {"agent-0": AgentAction("communicate", "agent-1", fact)},
        controlled_communication=True,
    )
    receiver_fact = Observation(
        "sensor:local",
        "resource-0",
        "located_at",
        "node-1",
        observer_id="agent-1",
        direct=True,
    )
    world.agents["agent-1"].memory.observe(receiver_fact)
    before = deepcopy(world.to_document())
    original = world._intervene_on_payload

    def fail_after_rng_use(observation: Observation) -> Observation:
        original(observation)
        raise RuntimeError("injected infrastructure failure")

    monkeypatch.setattr(world, "_intervene_on_payload", fail_after_rng_use)
    with pytest.raises(RuntimeError, match="injected infrastructure failure"):
        world.step(
            {
                "agent-0": AgentAction("move-right"),
                "agent-1": AgentAction("communicate", "agent-0", receiver_fact),
            },
            controlled_communication=True,
        )

    assert world.to_document() == before


def test_environmental_action_failure_is_recorded_and_round_commits() -> None:
    world = SharedWorld(
        WorldConfig(
            seed=23,
            initial_energy=1,
            energy_capacity=5,
            resource_energy_gain=4,
            movement_cost=2,
        )
    )

    events = world.step({"agent-0": AgentAction("move-right")})

    action = next(
        event
        for event in events
        if event.get("type") == "action" and event.get("agent") == "agent-0"
    )
    assert action["success"] is False
    assert action["failure_reason"] == "insufficient_energy"
    assert world.step_index == 1


def test_terminal_transition_is_marked_and_does_not_remain_pending() -> None:
    world = SharedWorld(WorldConfig(seed=14, max_steps=1))
    events = world.step({"agent-0": AgentAction("wait")})

    terminal_updates = [event for event in events if event.get("type") == "learning_update"]
    assert terminal_updates
    assert all(event.get("terminal") is True for event in terminal_updates)
    assert world._pending_transitions == {}


def test_tabular_policy_caps_q_values_and_experience_history() -> None:
    world = SharedWorld(WorldConfig(seed=18))
    policy = TabularQPolicy(0.5, 0.5, 0.0, max_q_entries=1, max_experiences=1)
    observation = world.sensor_view("agent-0")
    policy.learn(observation, AgentAction("wait"), 0.0, observation, 0)
    policy.learn(observation, AgentAction("move-right"), 1.0, observation, 1)

    assert len(policy.q_values) == len(policy.experiences) == 1
