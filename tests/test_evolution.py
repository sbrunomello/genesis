from __future__ import annotations

import random

from genesis.cognitive_core import Observation
from genesis.evolution import (
    Genome,
    LifecycleConfig,
    MutationConfig,
    PopulationLedger,
    create_founder,
    mutate_genome,
    reproduce_asexually,
    select_parent_ids,
)
from genesis.shared_world import WorldConfig
from genesis.tabular_policy import TabularQPolicy


def test_mutation_disabled_preserves_exact_genome() -> None:
    genome = Genome(0.2, 0.3, 0.8)
    child, mutations = mutate_genome(genome, random.Random(4), MutationConfig())
    assert child == genome
    assert mutations == ()


def test_mutation_is_seeded_and_stays_within_gene_bounds() -> None:
    genome = Genome(0.2, 0.3, 0.8)
    config = MutationConfig(probability_per_gene=1.0, standard_deviation=0.5)
    first = mutate_genome(genome, random.Random(42), config)
    second = mutate_genome(genome, random.Random(42), config)
    assert first == second
    assert first[0] != genome
    assert 0.01 <= first[0].learning_rate <= 1.0
    assert 0.0 <= first[0].exploration_rate <= 1.0
    assert 0.0 <= first[0].discount_factor <= 1.0


def test_offspring_inherit_only_genome_and_have_independent_cognition() -> None:
    config = WorldConfig(seed=3)
    parent = create_founder("founder", "node-0", config, Genome(0.2, 0.4, 0.8), 101)
    assert isinstance(parent.agent.policy, TabularQPolicy)
    parent.agent.policy.q_values["learned"] = 1.0
    parent.agent.memory.observe(Observation("sensor", "resource", "located_at", "node-2"))

    child = reproduce_asexually(
        parent,
        "founder-child-1",
        12,
        "node-1",
        config,
        MutationConfig(),
        random.Random(9),
        202,
    )

    assert child.genome == parent.genome
    assert child.lineage_id == parent.lineage_id
    assert child.parent_id == parent.agent.agent_id
    assert child.generation == parent.generation + 1
    assert child.agent.agent_id != parent.agent.agent_id
    assert child.rng_seed != parent.rng_seed
    assert child.agent.memory.episodes == []
    assert isinstance(child.agent.policy, TabularQPolicy)
    assert child.agent.policy.q_values == {}
    assert child.agent.policy.experiences == []
    assert child.agent.inventory == {}
    assert parent.descendants == [child.agent.agent_id]


def test_genes_configure_real_policy_parameters() -> None:
    config = WorldConfig(seed=7)
    record = create_founder("founder", "node-0", config, Genome(0.11, 0.72, 0.93), 33)
    assert isinstance(record.agent.policy, TabularQPolicy)
    assert record.agent.policy.learning_rate == 0.11
    assert record.agent.policy.exploration_rate == 0.72
    assert record.agent.policy.discount_factor == 0.93


def test_population_ledger_accounts_birth_energy_and_keeps_death_history() -> None:
    world_config = WorldConfig(seed=11)
    founder = create_founder("founder", "node-0", world_config, Genome(0.2, 0.2, 0.8), 101)
    founder.agent.energy = 20
    ledger = PopulationLedger(
        (founder,),
        LifecycleConfig(
            initial_population=1,
            population_limit=2,
            minimum_reproductive_age=0,
            reproduction_cost=3,
            offspring_initial_energy=4,
            minimum_birth_interval=2,
            metabolic_cost_per_step=1,
            maximum_age=20,
        ),
    )
    child = ledger.reproduce(
        "founder", 1, "node-1", world_config, MutationConfig(), random.Random(5), 202
    )
    assert child is not None
    assert founder.agent.energy == 13
    assert child.agent.energy == 4
    assert (
        ledger.reproduce(
            "founder", 2, "node-1", world_config, MutationConfig(), random.Random(5), 203
        )
        is None
    )
    ledger.kill(child.agent.agent_id, 3, "test_control")
    assert child.agent.agent_id in ledger.records
    assert child.agent.agent_id not in {record.agent.agent_id for record in ledger.living}
    assert ledger.events[-1]["cause"] == "test_control"


def test_population_limit_rejects_birth_without_charging_parent() -> None:
    world_config = WorldConfig(seed=12)
    founder = create_founder("founder", "node-0", world_config, Genome(0.2, 0.2, 0.8), 101)
    founder.agent.energy = 20
    ledger = PopulationLedger(
        (founder,),
        LifecycleConfig(
            initial_population=1,
            population_limit=1,
            minimum_reproductive_age=0,
        ),
    )
    assert (
        ledger.reproduce(
            "founder", 1, "node-1", world_config, MutationConfig(), random.Random(5), 202
        )
        is None
    )
    assert founder.agent.energy == 20


def test_selection_uses_environmental_performance_or_random_control() -> None:
    performance = {"candidate-a": 2.0, "candidate-b": 9.0, "candidate-c": 4.0}
    selected = select_parent_ids(performance, 2, "performance", random.Random(1))
    random_control = select_parent_ids(performance, 2, "random", random.Random(1))
    assert selected == ("candidate-b", "candidate-c")
    assert random_control == ("candidate-a", "candidate-c")
