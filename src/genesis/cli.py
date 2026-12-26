"""Command-line interface for local E01 research."""

import argparse
import hashlib
import json
import logging
import platform
import sys
import uuid
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import torch

from genesis import __version__
from genesis.checkpoint import load_checkpoint
from genesis.config import ExperimentConfig, load_config
from genesis.experiment import GroupResult, evaluate_pair, resolve_device, run_seed
from genesis.report import generate_report
from genesis.telemetry import persist, read_results


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
                "level": record.levelname,
                "event": record.getMessage(),
                **getattr(record, "fields", {}),
            },
            sort_keys=True,
        )


def _configure_logging() -> logging.Logger:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_JsonFormatter())
    logger = logging.getLogger("genesis")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def _source_digest() -> str:
    root = Path(__file__).resolve().parents[2]
    paths = sorted((root / "src" / "genesis").rglob("*.py"))
    paths.extend(sorted((root / "configs").glob("*.json")))
    paths.extend(
        root / name
        for name in (
            "pyproject.toml",
            "requirements-lock-common.txt",
            "requirements-lock-cpu.txt",
            "requirements-lock-cuda.txt",
        )
    )
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="genesis", description="Genesis E01 research tools")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("env", help="inspect Python, PyTorch, and compute devices")
    run = commands.add_parser("run", help="train and evaluate E01")
    run.add_argument("--profile", choices=("quick", "full"), default="quick")
    run.add_argument("--config", type=Path, help="load a complete, versionable JSON configuration")
    run.add_argument("--episodes", type=int)
    run.add_argument("--seeds", type=int, nargs="+")
    run.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    run.add_argument("--output", type=Path, default=Path("results/e01.sqlite3"))
    run.add_argument("--checkpoint-dir", type=Path, default=Path("results/checkpoints"))
    evaluation = commands.add_parser(
        "evaluate", help="evaluate a learned checkpoint without training"
    )
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--episodes", type=int, default=2_000)
    evaluation.add_argument("--seed", type=int, default=90_001)
    evaluation.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    report = commands.add_parser("report", help="generate a standalone HTML report")
    report.add_argument("--database", type=Path, default=Path("results/e01.sqlite3"))
    report.add_argument("--output", type=Path, default=Path("results/e01-report.html"))
    report.add_argument("--run-id")
    query = commands.add_parser("list", help="list records from the latest or selected run")
    query.add_argument("--database", type=Path, default=Path("results/e01.sqlite3"))
    query.add_argument("--run-id")
    return parser


def main() -> None:
    args = _parser().parse_args()
    logger = _configure_logging()
    if args.command == "env":
        print(
            json.dumps(
                {
                    "genesis": __version__,
                    "python": sys.version,
                    "platform": platform.platform(),
                    "torch": torch.__version__,
                    "numpy": np.__version__,
                    "cuda_available": torch.cuda.is_available(),
                    "cuda_version": torch.version.cuda,
                    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                },
                indent=2,
            )
        )
        return
    if args.command == "run":
        if args.config is not None:
            config = load_config(args.config)
        else:
            config = ExperimentConfig.quick() if args.profile == "quick" else ExperimentConfig()
        if args.episodes is not None:
            config = replace(config, episodes=args.episodes)
        if args.seeds is not None:
            config = replace(config, seeds=tuple(args.seeds))
        if args.device != "auto":
            config = replace(config, device=args.device)
        device = resolve_device(config.device)
        run_id = f"e01-{uuid.uuid4().hex[:12]}"
        rows: list[GroupResult] = []
        for seed in config.seeds:
            logger.info("seed_started", extra={"fields": {"seed": seed, "device": str(device)}})
            rows.extend(run_seed(config, seed, device, args.checkpoint_dir / f"e01-seed-{seed}.pt"))
        payload = {
            **config.to_dict(),
            "run_id": run_id,
            "genesis_version": __version__,
            "source_sha256": _source_digest(),
            "python": sys.version,
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        }
        persist(rows, payload, args.output)
        event_fields = {
            "run_id": run_id,
            "records": len(rows),
            "database": str(args.output),
        }
        logger.info("run_completed", extra={"fields": event_fields})
        print(f"Saved {len(rows)} group-seed records to {args.output} (run {run_id})")
        return
    if args.command == "evaluate":
        device = resolve_device(args.device)
        sender, receiver, metadata = load_checkpoint(args.checkpoint, device)
        metrics = evaluate_pair(
            sender, receiver, args.episodes, cast(int, metadata["symbols"]), args.seed, device
        )
        print(
            json.dumps(
                {"checkpoint": str(args.checkpoint), "metadata": metadata, **metrics}, indent=2
            )
        )
        return
    stored_rows = read_results(args.database, args.run_id)
    if args.command == "list":
        summary_fields = (
            "group",
            "seed",
            "accuracy",
            "mean_reward",
            "mutual_information_bits",
            "causal_accuracy",
            "parameter_count",
            "training_seconds",
        )
        summaries = [
            {key: row.get(key) for key in summary_fields}
            for row in stored_rows
        ]
        print(json.dumps(summaries, indent=2))
    else:
        generate_report(stored_rows, args.output)
        print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
