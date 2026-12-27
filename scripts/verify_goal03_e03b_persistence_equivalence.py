"""Verify the validated E03B matrix against a clean non-persistent rerun."""

from __future__ import annotations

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

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = (
    ROOT / "results/evidence/goal-03/e03b-evaluation-integrity/"
    "e03b-integrity-20261226T231935Z-bffcdf01/summary.json"
)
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


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify() -> Path:
    if _git("status", "--porcelain"):
        raise RuntimeError("equivalence verification requires a clean, committed worktree")
    reference_document = json.loads(REFERENCE.read_text(encoding="utf-8"))
    reference_runs: dict[str, list[dict[str, Any]]] = reference_document["raw_runs"]
    started = datetime.now(UTC)
    mismatches: list[str] = []
    compared = 0
    for condition in CONDITIONS:
        for archived_run in reference_runs[condition]:
            seed = int(archived_run["seed"])
            artifact_path = ROOT / archived_run["artifact"]
            archived_artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            expected = archived_artifact["result"]
            actual = json.loads(
                json.dumps(run_e03b_world(seed, condition, steps=24, persist=False))
            )
            compared += 1
            if actual != expected:
                different = sorted(
                    key
                    for key in set(actual) | set(expected)
                    if actual.get(key) != expected.get(key)
                )
                mismatches.append(f"{condition}/{seed}: fields differ: {different}")
    if mismatches:
        raise AssertionError("E03B equivalence failed:\n" + "\n".join(mismatches))

    run_id = (
        f"e03b-persistence-equivalence-{started.strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:8]}"
    )
    output_dir = ROOT / "results/evidence/goal-03/e03b-persistence-equivalence" / run_id
    output_dir.mkdir(parents=True, exist_ok=False)
    summary = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03b-persistence-equivalence",
        "created_utc": datetime.now(UTC).isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "worktree_dirty": False,
        "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "device": "cpu",
        "reference_summary": str(REFERENCE.relative_to(ROOT)),
        "reference_summary_sha256": _sha256(REFERENCE),
        "seeds": reference_document["preregistered_seed_set"],
        "conditions": list(CONDITIONS),
        "steps_per_episode": 24,
        "persisted_new_run_artifacts": False,
        "comparison": (
            "exact equality of every result field, including metrics, scenarios, and events"
        ),
        "runs_compared": compared,
        "mismatches": [],
        "passed": compared == 160,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    manifest = {
        "run_id": run_id,
        "goal": "03",
        "experiment": "e03b-persistence-equivalence",
        "seed": "not applicable (matrix: see summary)",
        "created_utc": summary["created_utc"],
        "git_commit": summary["git_commit"],
        "worktree_dirty": False,
        "software": summary["software"],
        "device": "cpu",
        "artifacts": {
            "summary.json": {
                "sha256": _sha256(output_dir / "summary.json"),
                "bytes": (output_dir / "summary.json").stat().st_size,
            }
        },
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return output_dir


if __name__ == "__main__":
    print(verify())
