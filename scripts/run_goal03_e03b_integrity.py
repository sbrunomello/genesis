"""Rerun only the corrected, preregistered E03B policy evaluation matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from genesis.experiments_goal03 import run_e03b_world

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


def _stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "sample_sd": None, "ci95_low": None, "ci95_high": None}
    mean = sum(values) / len(values)
    sd = (
        (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5
        if len(values) > 1
        else 0.0
    )
    critical = 2.093 if len(values) >= 20 else 2.262 if len(values) >= 10 else 0.0
    margin = critical * sd / len(values) ** 0.5
    return {
        "n": len(values),
        "mean": mean,
        "sample_sd": sd,
        "ci95_low": mean - margin,
        "ci95_high": mean + margin,
    }


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def run_matrix(seeds: list[int], steps: int) -> Path:
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or steps < 8:
        raise ValueError("seeds must be unique and non-negative; steps must be at least eight")
    if _git("status", "--porcelain"):
        raise RuntimeError("E03B integrity matrix requires a clean, committed worktree")
    commit = _git("rev-parse", "HEAD")
    started = datetime.now(UTC)
    runs: dict[str, list[dict[str, Any]]] = {condition: [] for condition in CONDITIONS}
    for condition in CONDITIONS:
        for seed in seeds:
            result = run_e03b_world(seed, condition, steps=steps, persist=True)
            runs[condition].append(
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
    summary = {
        "run_id": f"e03b-integrity-{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}",
        "goal": "03",
        "experiment": "e03b-evaluation-integrity-rerun",
        "preregistered_seed_set": seeds,
        "steps_per_episode": steps,
        "conditions": {
            condition: {
                metric: _stats(
                    [
                        float(run["evaluation"][metric])
                        for run in runs[condition]
                        if run["evaluation"].get(metric) is not None
                    ]
                )
                for metric in METRICS
                if any(metric in run["evaluation"] for run in runs[condition])
            }
            for condition in CONDITIONS
        },
        "paired_differences": {},
        "raw_runs": runs,
        "training_evaluation_separation": True,
        "evaluation_exploration_rate": 0.0,
        "evaluation_memory_protocol": (
            "fresh owner-scoped semantic and episodic memories; evidence is accumulated only "
            "through local observations and authorized delivered messages during evaluation"
        ),
        "created_utc": datetime.now(UTC).isoformat(),
        "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "device": "cpu",
        "git_commit": commit,
        "worktree_dirty": False,
        "protocol": {
            "conditions": list(CONDITIONS),
            "training_steps": steps,
            "evaluation_steps": steps,
            "training_exploration_rate": 0.15,
            "evaluation_exploration_rate": 0.0,
            "confidence_interval": "two-sided 95% Student t; paired by seed",
            "t_critical_n20": 2.093,
            "paired_contrasts": [
                ["learned_silent", "frozen_silent"],
                ["learned_autonomous", "frozen_autonomous"],
                ["learned_autonomous", "learned_silent"],
                ["content_truthful", "content_randomized"],
            ],
        },
    }
    pairs = (
        ("learned_minus_frozen_silent", "learned_silent", "frozen_silent"),
        ("learned_minus_frozen_autonomous", "learned_autonomous", "frozen_autonomous"),
        ("autonomous_minus_silent_learned", "learned_autonomous", "learned_silent"),
        ("truthful_minus_randomized", "content_truthful", "content_randomized"),
    )
    for label, first, second in pairs:
        first_by_seed = {run["seed"]: run["evaluation"] for run in runs[first]}
        second_by_seed = {run["seed"]: run["evaluation"] for run in runs[second]}
        summary["paired_differences"][label] = {
            metric: _stats(
                [
                    float(first_by_seed[seed][metric]) - float(second_by_seed[seed][metric])
                    for seed in seeds
                ]
            )
            for metric in METRICS
            if all(
                first_by_seed[seed].get(metric) is not None
                and second_by_seed[seed].get(metric) is not None
                for seed in seeds
            )
        }
    output = Path("results/evidence/goal-03/e03b-evaluation-integrity") / summary["run_id"]
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    source_paths = sorted(Path("src/genesis").glob("*.py")) + [
        Path(__file__),
        Path("scripts/run_goal03_stabilization.py"),
    ]
    artifact_records = []
    for run_list in runs.values():
        for run in run_list:
            path = Path(run["artifact"])
            artifact_records.append(
                {
                    "path": str(path),
                    "size_bytes": path.stat().st_size,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
    manifest = {
        "run_id": summary["run_id"],
        "goal": "03",
        "experiment": summary["experiment"],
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
                "size_bytes": summary_path.stat().st_size,
                "sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            },
            *artifact_records,
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 121)))
    parser.add_argument("--steps", type=int, default=24)
    args = parser.parse_args()
    print(run_matrix(args.seeds, args.steps))


if __name__ == "__main__":
    main()
