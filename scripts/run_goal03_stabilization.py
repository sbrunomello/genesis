"""Run and aggregate the preregistered final Goal 03 comparison matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from genesis.experiments_goal03 import run_e03a, run_e03b_world

CONDITIONS = (
    "learned_silent",
    "frozen_silent",
    "learned_autonomous",
    "frozen_autonomous",
    "predefined_reference",
    "content_truthful",
    "content_randomized",
    "oracle",
)
METRICS = (
    "resource_collected",
    "resource_collected_after_change",
    "resource_collected_before_change",
    "resource_collected_after_change",
    "resource_used",
    "resource_remaining",
    "resource_in_inventory",
    "resource_discarded",
    "resource_capacity_total",
    "resource_conservation_error",
    "virtual_energy_spent",
    "collection_per_virtual_energy",
    "active_agent_steps",
    "active_information_entries",
    "stale_information_entries",
    "message_proposals",
    "messages_sent",
    "messages_received",
    "valid_messages_received",
    "invalid_messages_received",
    "message_payload_bytes",
    "message_virtual_energy_cost",
    "policy_decisions",
    "learned_q_state_decisions",
    "learned_q_state_count",
    "learned_q_states_visited",
    "learned_q_state_coverage",
    "evaluation_exploration_rate",
    "navigation_from_received_information",
    "collections_by_valid_message_receiver",
    "learning_update_events",
)


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "ci95_low": None, "ci95_high": None}
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    critical = 2.093 if len(values) >= 20 else 2.262 if len(values) >= 10 else 0.0
    margin = critical * sd / len(values) ** 0.5
    return {
        "n": len(values),
        "mean": mean,
        "sample_sd": sd,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def run_matrix(seeds: list[int], capacities: list[int], steps: int) -> Path:
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0:
        raise ValueError("seeds must be a non-empty unique set of non-negative integers")
    if not capacities or min(capacities) < 1 or steps < 8:
        raise ValueError("capacities and episode horizon must be positive and bounded")
    dirty = bool(_git("status", "--porcelain"))
    if dirty:
        raise RuntimeError("final matrix requires a clean, committed worktree")
    commit = _git("rev-parse", "HEAD")
    started = datetime.now(UTC)
    e03a_runs: dict[str, list[dict[str, Any]]] = {str(capacity): [] for capacity in capacities}
    for capacity in capacities:
        for seed in seeds:
            result = run_e03a(seed=seed, replay_capacity=capacity)
            e03a_runs[str(capacity)].append(
                {
                    "seed": seed,
                    "artifact": result["artifact"],
                    "retention_accuracy": result["phase_metrics"][-1]["replay_retention_accuracy"],
                    "acquisition_accuracy": result["phase_metrics"][-1][
                        "replay_acquisition_accuracy"
                    ],
                    "forgetting": result["phase_metrics"][-1]["replay_forgetting"],
                    "generalization_accuracy": result["phase_metrics"][-1][
                        "replay_generalization_accuracy"
                    ],
                    "hybrid_accuracy": result["phase_metrics"][-1]["hybrid_accuracy"],
                    "hybrid_generalization_accuracy": result["phase_metrics"][-1][
                        "hybrid_generalization_accuracy"
                    ],
                    "config": result["config"],
                }
            )
    e03b_runs: dict[str, list[dict[str, Any]]] = {condition: [] for condition in CONDITIONS}
    for condition in CONDITIONS:
        for seed in seeds:
            result = run_e03b_world(seed, condition, steps=steps)
            e03b_runs[condition].append(
                {
                    "seed": seed,
                    "artifact": result["artifact"],
                    "training": result["training"]["metrics"],
                    "evaluation": result["evaluation"]["metrics"],
                    "training_scenario": result["training"]["scenario"],
                    "evaluation_scenario": result["evaluation"]["scenario"],
                    "config": result["config"],
                }
            )
    e03a_summary: dict[str, dict[str, Any]] = {}
    for capacity, runs in e03a_runs.items():
        e03a_summary[capacity] = {
            metric: _stats([float(run[metric]) for run in runs if run[metric] is not None])
            for metric in (
                "retention_accuracy",
                "acquisition_accuracy",
                "forgetting",
                "generalization_accuracy",
                "hybrid_accuracy",
                "hybrid_generalization_accuracy",
            )
        }
    e03b_summary = {
        condition: {
            metric: _stats(
                [
                    float(run["evaluation"][metric])
                    for run in runs
                    if run["evaluation"][metric] is not None
                ]
            )
            for metric in METRICS
        }
        for condition, runs in e03b_runs.items()
    }
    pair_comparisons: dict[str, dict[str, Any]] = {}
    for label, first, second in (
        ("learned_minus_frozen_silent", "learned_silent", "frozen_silent"),
        ("learned_minus_frozen_autonomous", "learned_autonomous", "frozen_autonomous"),
        ("autonomous_minus_silent_learned", "learned_autonomous", "learned_silent"),
        ("truthful_minus_randomized", "content_truthful", "content_randomized"),
    ):
        first_by_seed = {run["seed"]: run["evaluation"] for run in e03b_runs[first]}
        second_by_seed = {run["seed"]: run["evaluation"] for run in e03b_runs[second]}
        pair_comparisons[label] = {
            metric: _stats(
                [
                    float(first_by_seed[seed][metric]) - float(second_by_seed[seed][metric])
                    for seed in seeds
                ]
            )
            for metric in METRICS
            if all(
                first_by_seed[seed][metric] is not None and second_by_seed[seed][metric] is not None
                for seed in seeds
            )
        }
    run_id = f"matrix-{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/evidence/goal-03/e03-final-stabilization") / run_id
    output.mkdir(parents=True, exist_ok=False)
    summary: dict[str, Any] = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03-final-stabilization-matrix",
        "preregistered_seed_set": seeds,
        "steps_per_episode": steps,
        "e03a": e03a_summary,
        "e03b": e03b_summary,
        "paired_differences": pair_comparisons,
        "raw_runs": {"e03a": e03a_runs, "e03b": e03b_runs},
        "controls": list(CONDITIONS),
        "training_evaluation_separation": True,
        "created_utc": datetime.now(UTC).isoformat(),
        "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "device": "cpu",
        "git_commit": commit,
        "worktree_dirty": False,
        "protocol": {
            "e03a_capacities": capacities,
            "e03b_steps_training": steps,
            "e03b_steps_evaluation": steps,
            "confidence_interval": (
                "two-sided 95% Student t across independent seeds; paired differences by seed"
            ),
            "t_critical_n20": 2.093,
            "t_critical_n10": 2.262,
        },
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    source_paths = sorted(Path("src/genesis").glob("*.py")) + [Path(__file__)]
    manifest = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03-final-stabilization-matrix",
        "seed": seeds,
        "created_utc": summary["created_utc"],
        "git_commit": commit,
        "worktree_dirty": False,
        "configuration": summary["protocol"],
        "software_device": summary["software"],
        "device": "cpu",
        "source_sha256": {
            path.as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_paths
        },
        "artifacts": [
            {
                "path": summary_path.name,
                "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
                "size_bytes": summary_path.stat().st_size,
            }
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 121)))
    parser.add_argument("--capacities", type=int, nargs="+", default=[6, 12, 24])
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    print(run_matrix(args.seeds, args.capacities, args.steps))


if __name__ == "__main__":
    main()
