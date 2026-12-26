"""Architecture-independent observations and actuator requests for simulated bodies."""

from __future__ import annotations

from dataclasses import dataclass

from genesis.cognitive_core import Observation


@dataclass(frozen=True, slots=True)
class VisibleResource:
    resource_id: str
    units: int


@dataclass(frozen=True, slots=True)
class KnownFact:
    """One semantic memory item and whether its original observation is still valid."""

    observation: Observation
    active: bool


@dataclass(frozen=True, slots=True)
class WorldObservation:
    """One individual's authorized local sensor output at a discrete time."""

    observer_id: str
    step: int
    node: str
    neighbors: tuple[str, str]
    energy: int
    visible_resources: tuple[VisibleResource, ...]
    inventory: tuple[VisibleResource, ...] = ()
    known_facts: tuple[KnownFact, ...] = ()
    authorized_recipients: tuple[str, ...] = ()
    energy_capacity: int = 20
    terminal: bool = False


@dataclass(frozen=True, slots=True)
class AgentAction:
    """An actuator request whose consequences are resolved by an environment adapter."""

    kind: str
    target: str | None = None
    observation: Observation | None = None
