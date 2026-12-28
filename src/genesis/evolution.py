"""Small, explicit digital inheritance primitives for Goal 04 experiments."""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Literal

from genesis.cognitive_core import IndividualMemory
from genesis.shared_world import WorldAgent, WorldConfig, _default_policy
from genesis.tabular_policy import TabularQPolicy

GenomeName = Literal["learning_rate", "exploration_rate", "discount_factor"]
GENE_BOUNDS: dict[GenomeName, tuple[float, float]] = {
    "learning_rate": (0.01, 1.0),
    "exploration_rate": (0.0, 1.0),
    "discount_factor": (0.0, 1.0),
}


@dataclass(frozen=True, slots=True)
class Genome:
    """Versioned genes that directly configure the existing tabular Q policy."""

    learning_rate: float
    exploration_rate: float
    discount_factor: float
    version: int = 1

    def __post_init__(self) -> None:
        if self.version != 1:
            raise ValueError("unsupported genome version")
        for gene, (minimum, maximum) in GENE_BOUNDS.items():
            value = getattr(self, gene)
            if not minimum <= value <= maximum:
                raise ValueError(f"{gene} must be in [{minimum}, {maximum}]")

    def to_document(self) -> dict[str, float | int]:
        return {
            "version": self.version,
            "learning_rate": self.learning_rate,
            "exploration_rate": self.exploration_rate,
            "discount_factor": self.discount_factor,
        }


@dataclass(frozen=True, slots=True)
class Mutation:
    gene: GenomeName
    previous: float
    value: float


@dataclass(slots=True)
class IndividualRecord:
    """Research identity and genealogy; no ancestral cognition is held here."""

    agent: WorldAgent
    lineage_id: str
    parent_id: str | None
    generation: int
    birth_step: int
    genome: Genome
    rng_seed: int
    age: int = 0
    alive: bool = True
    death_step: int | None = None
    death_cause: str | None = None
    mutations: tuple[Mutation, ...] = ()
    last_birth_step: int | None = None
    descendants: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.generation < 0 or self.birth_step < 0 or self.age < 0:
            raise ValueError("generation, birth step, and age must be non-negative")
        if self.alive and (self.death_step is not None or self.death_cause is not None):
            raise ValueError("living individual cannot have death metadata")
        if not self.alive and (self.death_step is None or not self.death_cause):
            raise ValueError("dead individual requires death step and cause")


@dataclass(frozen=True, slots=True)
class MutationConfig:
    probability_per_gene: float = 0.0
    standard_deviation: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability_per_gene <= 1.0:
            raise ValueError("mutation probability must be in [0, 1]")
        if self.standard_deviation < 0.0:
            raise ValueError("mutation standard deviation must be non-negative")


@dataclass(frozen=True, slots=True)
class LifecycleConfig:
    """Bounded ecological costs and eligibility rules for a population run."""

    initial_population: int = 8
    population_limit: int = 32
    minimum_reproductive_age: int = 4
    reproduction_cost: int = 4
    offspring_initial_energy: int = 4
    minimum_birth_interval: int = 5
    metabolic_cost_per_step: int = 1
    maximum_age: int = 100

    def __post_init__(self) -> None:
        if not 1 <= self.initial_population <= self.population_limit:
            raise ValueError("initial_population must fit within population_limit")
        if not 1 <= self.population_limit <= 32:
            raise ValueError("population_limit must be in 1..32")
        if (
            min(
                self.minimum_reproductive_age,
                self.reproduction_cost,
                self.offspring_initial_energy,
                self.minimum_birth_interval,
                self.metabolic_cost_per_step,
                self.maximum_age,
            )
            < 0
        ):
            raise ValueError("lifecycle costs and ages must be non-negative")
        if self.maximum_age < 1:
            raise ValueError("maximum_age must be positive")


class PopulationLedger:
    """Deterministic identity and lifecycle registry for an evolutionary extension."""

    def __init__(self, records: tuple[IndividualRecord, ...], config: LifecycleConfig) -> None:
        if len(records) != config.initial_population:
            raise ValueError("founder count must match initial_population")
        ids = [record.agent.agent_id for record in records]
        if len(ids) != len(set(ids)) or any(not record.alive for record in records):
            raise ValueError("founders must have unique identities and be alive")
        self.config = config
        self.records: dict[str, IndividualRecord] = {
            record.agent.agent_id: record for record in records
        }
        self.events: list[dict[str, object]] = [
            {
                "type": "birth",
                "agent": record.agent.agent_id,
                "parent": None,
                "lineage": record.lineage_id,
                "generation": record.generation,
                "step": record.birth_step,
                "genes": record.genome.to_document(),
            }
            for record in records
        ]
        self._next_identity = len(records)

    @property
    def living(self) -> tuple[IndividualRecord, ...]:
        return tuple(record for record in self.records.values() if record.alive)

    def can_reproduce(self, agent_id: str, step: int) -> bool:
        """Check local body resources and global slot availability at resolution time."""
        parent = self.records[agent_id]
        last_birth = parent.last_birth_step
        interval_ok = last_birth is None or step - last_birth >= self.config.minimum_birth_interval
        return (
            parent.alive
            and parent.age >= self.config.minimum_reproductive_age
            and parent.agent.energy
            >= self.config.reproduction_cost + self.config.offspring_initial_energy
            and len(self.living) < self.config.population_limit
            and interval_ok
        )

    def reproduce(
        self,
        agent_id: str,
        step: int,
        node: str,
        world_config: WorldConfig,
        mutation_config: MutationConfig,
        mutation_rng: random.Random,
        policy_seed: int,
    ) -> IndividualRecord | None:
        """Resolve a birth and account for the parent's full virtual energy transfer."""
        if not self.can_reproduce(agent_id, step):
            self.events.append({"type": "birth_rejected", "agent": agent_id, "step": step})
            return None
        parent = self.records[agent_id]
        parent.agent.energy -= self.config.reproduction_cost + self.config.offspring_initial_energy
        child_id = f"individual-{self._next_identity:08d}"
        while child_id in self.records:
            self._next_identity += 1
            child_id = f"individual-{self._next_identity:08d}"
        self._next_identity += 1
        child = reproduce_asexually(
            parent,
            child_id,
            step,
            node,
            world_config,
            mutation_config,
            mutation_rng,
            policy_seed,
        )
        child.agent.energy = self.config.offspring_initial_energy
        self.records[child_id] = child
        self.events.append(
            {
                "type": "birth",
                "agent": child_id,
                "parent": agent_id,
                "lineage": child.lineage_id,
                "generation": child.generation,
                "step": step,
                "genes": child.genome.to_document(),
                "mutations": [asdict(mutation) for mutation in child.mutations],
                "energy_transferred": self.config.offspring_initial_energy,
                "reproduction_cost": self.config.reproduction_cost,
            }
        )
        return child

    def advance_lifecycle(self, step: int) -> None:
        """Age living records and apply fixed metabolic and maximum-age rules."""
        for record in self.living:
            record.age += 1
            record.agent.energy = max(0, record.agent.energy - self.config.metabolic_cost_per_step)
            if record.agent.energy == 0:
                self.kill(record.agent.agent_id, step, "energy_depletion")
            elif record.age >= self.config.maximum_age:
                self.kill(record.agent.agent_id, step, "maximum_age")

    def kill(self, agent_id: str, step: int, cause: str) -> None:
        """Record death once and retain genealogy without keeping the individual active."""
        record = self.records[agent_id]
        if not record.alive:
            raise ValueError("individual is already dead")
        record.alive = False
        record.death_step = step
        record.death_cause = cause
        removed_energy = record.agent.energy
        removed_inventory = dict(record.agent.inventory)
        record.agent.energy = 0
        record.agent.inventory.clear()
        self.events.append(
            {
                "type": "death",
                "agent": agent_id,
                "step": step,
                "cause": cause,
                "energy_removed": removed_energy,
                "inventory_removed": removed_inventory,
            }
        )


def derive_seed(seed: int, stream: str) -> int:
    """Derive a stable seed without Python's process-randomized hash()."""
    digest = hashlib.sha256(f"genesis-goal04:{seed}:{stream}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def founder_genome(rng: random.Random) -> Genome:
    """Draw non-decorative policy parameters from uniform bounded distributions."""
    return Genome(
        learning_rate=rng.uniform(*GENE_BOUNDS["learning_rate"]),
        exploration_rate=rng.uniform(*GENE_BOUNDS["exploration_rate"]),
        discount_factor=rng.uniform(*GENE_BOUNDS["discount_factor"]),
    )


def mutate_genome(
    inherited: Genome, rng: random.Random, config: MutationConfig
) -> tuple[Genome, tuple[Mutation, ...]]:
    """Apply independent per-gene Gaussian mutation and clamp to declared bounds."""
    values: dict[str, float] = {}
    mutations: list[Mutation] = []
    for gene in GENE_BOUNDS:
        previous = getattr(inherited, gene)
        value = previous
        if rng.random() < config.probability_per_gene:
            minimum, maximum = GENE_BOUNDS[gene]
            value = min(maximum, max(minimum, rng.gauss(previous, config.standard_deviation)))
            if value != previous:
                mutations.append(Mutation(gene, previous, value))
        values[gene] = value
    return Genome(**values), tuple(mutations)  # type: ignore[arg-type]


def create_founder(
    agent_id: str, node: str, config: WorldConfig, genome: Genome, rng_seed: int
) -> IndividualRecord:
    """Create an independently seeded founder with empty memory and policy."""
    base = _default_policy(agent_id, config)
    if not isinstance(base, TabularQPolicy):
        raise TypeError("evolution currently requires the existing tabular Q policy")
    policy = TabularQPolicy(
        learning_rate=genome.learning_rate,
        discount_factor=genome.discount_factor,
        exploration_rate=genome.exploration_rate,
        movement_cost=base.movement_cost,
        collection_cost=base.collection_cost,
        communication_cost=base.communication_cost,
        communication_enabled=base.communication_enabled,
        max_q_entries=base.max_q_entries,
        max_experiences=base.max_experiences,
    )
    agent = WorldAgent(
        agent_id=agent_id,
        node=node,
        energy=config.initial_energy,
        memory=IndividualMemory(
            agent_id,
            max_episodes=config.max_memory_episodes,
            max_semantic_facts=config.max_memory_facts,
            max_contradictions_per_fact=config.max_contradictions_per_fact,
        ),
        policy=policy,
    )
    return IndividualRecord(agent, agent_id, None, 0, 0, genome, rng_seed)


def reproduce_asexually(
    parent: IndividualRecord,
    child_id: str,
    birth_step: int,
    node: str,
    world_config: WorldConfig,
    mutation_config: MutationConfig,
    mutation_rng: random.Random,
    policy_rng_seed: int,
) -> IndividualRecord:
    """Create an offspring with inherited genes and fresh cognitive state."""
    if not parent.alive:
        raise ValueError("dead individuals cannot reproduce")
    genome, mutations = mutate_genome(parent.genome, mutation_rng, mutation_config)
    child = create_founder(child_id, node, world_config, genome, policy_rng_seed)
    child.lineage_id = parent.lineage_id
    child.parent_id = parent.agent.agent_id
    child.generation = parent.generation + 1
    child.birth_step = birth_step
    child.mutations = mutations
    parent.descendants.append(child_id)
    parent.last_birth_step = birth_step
    return child


def select_parent_ids(
    performance: dict[str, float],
    count: int,
    method: Literal["performance", "random"],
    rng: random.Random,
) -> tuple[str, ...]:
    """Select IDs using only the declared environmental score or random control."""
    if count < 1 or count > len(performance):
        raise ValueError("selection count must be within the candidate population")
    if not performance or any(
        not math.isfinite(value) or value < 0.0 for value in performance.values()
    ):
        raise ValueError("performance scores must be finite and non-negative")
    if method == "random":
        return tuple(rng.sample(list(performance), count))
    if method != "performance":
        raise ValueError("unsupported selection method")
    return tuple(
        agent_id
        for agent_id, _score in sorted(performance.items(), key=lambda item: (-item[1], item[0]))[
            :count
        ]
    )
