from __future__ import annotations

import pytest

from genesis.cognitive_core import IndividualMemory, Observation
from genesis.experiments_goal03 import run_e03a, run_e03b


def test_structured_memory_is_owner_scoped_and_validates_sources() -> None:
    alice = IndividualMemory("alice")
    bob = IndividualMemory("bob")
    fact = Observation("sensor", "stone", "color", "blue")
    alice.observe(fact)
    assert alice.query("stone", "color") == "blue"
    assert bob.query("stone", "color") is None
    with pytest.raises(ValueError):
        Observation("", "stone", "color", "blue")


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


@pytest.mark.parametrize(
    "condition,expected", [("silent", 1), ("random", 1), ("useful", 2), ("oracle", 2)]
)
def test_e03b_communication_intervention_changes_shared_access(
    tmp_path, monkeypatch, condition, expected
) -> None:
    monkeypatch.chdir(tmp_path)
    result = run_e03b(seed=5, agents=4, condition=condition, steps=4)
    assert result["resource_collected"] == expected
    assert result["emergence_claim"] is False
    assert all(value >= 0 for value in result["energy_remaining"].values())
    assert result["resource_remaining"] == 2 - expected
    expected_owners = 4 if condition in {"useful", "oracle"} else 1
    assert result["shared_knowledge_owners"] == expected_owners
    assert len(result["individuals"]) == 4
    assert all(
        "memories" in individual and "energy" in individual for individual in result["individuals"]
    )
    messages = [event for event in result["events"] if event["type"] == "message"]
    assert all({"subject", "relation", "value"} <= event["payload"].keys() for event in messages)


def test_e03b_persistence_refuses_overwrite(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    output = tmp_path / "saved.json"
    run_e03b(seed=5, agents=2, condition="useful", steps=1, persist=output)
    with pytest.raises(FileExistsError):
        run_e03b(seed=5, agents=2, condition="useful", steps=1, persist=output)
