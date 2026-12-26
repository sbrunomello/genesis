"""Run bounded SharedWorld CPU and Python-heap benchmarks with hashed evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
import tracemalloc
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from genesis.shared_world import SharedWorld, WorldConfig


def _git_identity() -> tuple[str, bool | str]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], check=True, capture_output=True, text=True
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", "unknown"


def benchmark(seed: int, steps: int, output_root: Path) -> dict[str, Any]:
    config = WorldConfig(seed=seed, max_steps=steps)
    world = SharedWorld(config)
    tracemalloc.start()
    started = time.perf_counter()
    for _ in range(steps):
        world.step()
    elapsed = time.perf_counter() - started
    _, peak_python_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    state_bytes = len(json.dumps(world.to_document(), sort_keys=True).encode("utf-8"))
    result = {
        "run_id": world.run_id,
        "goal": "03",
        "experiment": "shared-world-benchmark",
        "seed": seed,
        "created_utc": datetime.now(UTC).isoformat(),
        "config": asdict(config),
        "software": {"python": platform.python_version(), "platform": platform.platform()},
        "device": "cpu",
        "metrics": {
            "steps": steps,
            "elapsed_seconds": elapsed,
            "steps_per_second": steps / elapsed if elapsed else 0.0,
            "milliseconds_per_step": elapsed * 1000 / steps,
            "peak_traced_python_bytes": peak_python_bytes,
            "serialized_state_bytes": state_bytes,
            "event_count": len(world.events),
            "individual_q_entries": sum(len(agent.q_values) for agent in world.agents.values()),
        },
        "memory_metric_scope": (
            "tracemalloc Python allocations; excludes native allocator and GPU memory"
        ),
    }
    folder = output_root / world.run_id
    folder.mkdir(parents=True, exist_ok=False)
    result_path = folder / "benchmark.json"
    result_bytes = json.dumps(result, indent=2, sort_keys=True).encode("utf-8")
    result_path.write_bytes(result_bytes)
    snapshot_path = folder / "snapshot.json"
    world.save_snapshot(snapshot_path)
    commit, dirty = _git_identity()
    manifest = {
        "run_id": world.run_id,
        "goal": "03",
        "experiment": "shared-world-benchmark",
        "seed": seed,
        "created_utc": result["created_utc"],
        "git_commit": commit,
        "worktree_dirty": dirty,
        "configuration": result["config"],
        "software_device": result["software"],
        "device": "cpu",
        "artifacts": [
            {
                "path": result_path.name,
                "sha256": hashlib.sha256(result_bytes).hexdigest(),
                "size_bytes": len(result_bytes),
            },
            {
                "path": snapshot_path.name,
                "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                "size_bytes": snapshot_path.stat().st_size,
            },
        ],
    }
    (folder / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    return {"artifact": str(result_path), **result["metrics"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=(11, 23, 37))
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument(
        "--output-root", type=Path, default=Path("results/evidence/goal-03/shared-world-benchmark")
    )
    args = parser.parse_args()
    if any(seed < 0 for seed in args.seeds) or not 1 <= args.steps <= 100_000:
        parser.error("seeds must be non-negative and steps must be in 1..100000")
    for seed in args.seeds:
        print(json.dumps(benchmark(seed, args.steps, args.output_root), sort_keys=True))


if __name__ == "__main__":
    main()
