"""Copy experiment artifacts into a run folder and write a verifiable manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_metadata(root: Path) -> tuple[str, bool]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, check=True, capture_output=True, text=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=root,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return commit, dirty
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True


def archive(
    root: Path,
    goal: str,
    experiment: str,
    run_id: str,
    seed: str,
    artifacts: list[Path],
    config: Path | None,
    notes: str,
    experiment_commit: str,
    experiment_worktree_dirty: bool | None,
) -> Path:
    destination = root / "results" / "evidence" / f"goal-{goal}" / experiment / run_id
    if destination.exists():
        raise FileExistsError(f"evidence destination already exists: {destination}")
    destination.mkdir(parents=True)
    files: list[dict[str, str | int]] = []
    sources = [*artifacts, *([config] if config is not None else [])]
    for source in sources:
        resolved = source.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"artifact is not a file: {source}")
        try:
            relative = resolved.relative_to(root.resolve())
        except ValueError:
            relative = Path("external") / resolved.name
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved, target)
        files.append(
            {
                "path": target.relative_to(destination).as_posix(),
                "source": str(resolved),
                "size_bytes": target.stat().st_size,
                "sha256": sha256(target),
            }
        )

    commit, dirty = git_metadata(root)
    manifest: dict[str, Any] = {
        "goal": goal,
        "experiment": experiment,
        "run_id": run_id,
        "seed": seed,
        "archived_utc": datetime.now(UTC).isoformat(),
        "experiment_git_commit": experiment_commit,
        "experiment_worktree_dirty": experiment_worktree_dirty,
        "archive_git_commit": commit,
        "worktree_dirty_at_archive": dirty,
        "notes": notes,
        "configuration_artifact": str(config) if config is not None else None,
        "artifacts": files,
    }
    (destination / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--goal", required=True, help="goal number, for example 02")
    parser.add_argument("--experiment", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--seed", required=True, help="integer seed or 'not applicable'")
    parser.add_argument("--artifact", action="append", type=Path, default=[])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--notes", default="")
    parser.add_argument(
        "--experiment-commit", default="unknown", help="verified commit used by the experiment"
    )
    parser.add_argument(
        "--experiment-worktree-dirty",
        choices=("yes", "no", "unknown"),
        default="unknown",
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    output = archive(
        args.root.resolve(),
        args.goal,
        args.experiment,
        args.run_id,
        args.seed,
        args.artifact,
        args.config,
        args.notes,
        args.experiment_commit,
        {"yes": True, "no": False, "unknown": None}[args.experiment_worktree_dirty],
    )
    print(output)


if __name__ == "__main__":
    main()
