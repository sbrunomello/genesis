"""Measure bounded SharedWorld growth at fixed horizons without convergence claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import subprocess
import time
import tracemalloc
import uuid
from datetime import UTC, datetime
from pathlib import Path

import torch

from genesis.shared_world import SharedWorld, WorldConfig


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def benchmark(steps: list[int], seed: int = 701) -> Path:
    if not steps or any(value not in {100, 1000, 10_000} for value in steps):
        raise ValueError("benchmark steps must be selected from 100, 1000, and 10000")
    if _git("status", "--porcelain"):
        raise RuntimeError("benchmarks require a clean committed worktree")
    commit = _git("rev-parse", "HEAD")
    run_id = f"world-scale-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    output = Path("results/evidence/goal-03/shared-world-scalability") / run_id
    output.mkdir(parents=True, exist_ok=False)
    progress_path = output / "benchmark-progress.json"
    rows = []
    snapshot_paths = []

    def save_progress(status: str) -> None:
        progress = {
            "run_id": run_id,
            "goal": "03",
            "experiment": "shared-world-scalability",
            "status": status,
            "seed": seed,
            "created_utc": datetime.now(UTC).isoformat(),
            "git_commit": commit,
            "worktree_dirty": False,
            "configuration": {"steps": steps, "seed": seed},
            "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
            "device": "cpu",
            "completed_horizons": [row["steps"] for row in rows],
            "rows": rows,
        }
        temporary = progress_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(progress, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(progress_path)

    save_progress("in_progress")
    for horizon in steps:
        config = WorldConfig(
            seed=seed,
            max_steps=horizon,
            initial_energy=20,
            energy_capacity=24,
            movement_cost=0,
            collection_cost=0,
            communication_cost=0,
            resource_sites=(("resource-0", "node-1", 8),),
            resource_regeneration_interval=10,
            resource_regeneration_units=2,
            max_memory_episodes=512,
            max_policy_experiences=1024,
            max_q_entries=1024,
            max_event_records=horizon * 64 + 1000,
        )
        world = SharedWorld(config, run_id=f"{run_id}-{horizon}")
        elapsed_steps: list[float] = []
        tracemalloc.start()
        started = time.perf_counter()
        for _ in range(horizon):
            tick = time.perf_counter()
            world.step()
            elapsed_steps.append(time.perf_counter() - tick)
        elapsed = time.perf_counter() - started
        _current_bytes, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        snapshot = world.save_snapshot(output / f"snapshot-{horizon}.json")
        snapshot_paths.append(snapshot)
        rows.append(
            {
                "run_id": world.run_id,
                "goal": "03",
                "experiment": "shared-world-scalability",
                "seed": seed,
                "created_utc": datetime.now(UTC).isoformat(),
                "git_commit": commit,
                "worktree_dirty": False,
                "configuration": config.__dict__
                if hasattr(config, "__dict__")
                else {field: getattr(config, field) for field in config.__dataclass_fields__},
                "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
                "device": "cpu",
                "steps": horizon,
                "elapsed_seconds": elapsed,
                "throughput_steps_per_second": horizon / elapsed,
                "latency_ms_mean": statistics.fmean(elapsed_steps) * 1000,
                "latency_ms_p50": statistics.median(elapsed_steps) * 1000,
                "latency_ms_p95": sorted(elapsed_steps)[max(0, int(0.95 * len(elapsed_steps)) - 1)]
                * 1000,
                "event_count": len(world.events),
                "memory_episode_counts": {
                    key: len(agent.memory.episodes) for key, agent in world.agents.items()
                },
                "q_entry_counts": {key: len(agent.q_values) for key, agent in world.agents.items()},
                "experience_counts": {
                    key: len(agent.experiences) for key, agent in world.agents.items()
                },
                "python_tracemalloc_peak_bytes": peak_bytes,
                "snapshot_path": str(snapshot),
                "snapshot_bytes": snapshot.stat().st_size,
            }
        )
        save_progress("in_progress")
    result_path = output / "benchmark.json"
    result_path.write_text(json.dumps(rows, indent=2, sort_keys=True), encoding="utf-8")
    save_progress("complete")
    artifacts = [result_path, progress_path, *snapshot_paths]
    manifest = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "shared-world-scalability",
        "seed": seed,
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": commit,
        "worktree_dirty": False,
        "configuration": {"steps": steps, "seed": seed},
        "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "device": "cpu",
        "artifacts": [
            {
                "path": path.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "size_bytes": path.stat().st_size,
            }
            for path in artifacts
        ],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return result_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, nargs="+", default=[100, 1000, 10_000])
    parser.add_argument("--seed", type=int, default=701)
    args = parser.parse_args()
    print(benchmark(args.steps, args.seed))


if __name__ == "__main__":
    main()
