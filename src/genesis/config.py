"""Validated configuration for the E01 experiment."""

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    episodes: int = 10_000
    seeds: tuple[int, ...] = (11, 23, 37, 41, 53)
    symbols: int = 4
    hidden_size: int = 32
    learning_rate: float = 0.01
    baseline_rate: float = 0.05
    eval_episodes: int = 2_000
    eval_interval: int = 200
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.episodes < 1 or self.eval_episodes < 1 or self.eval_interval < 1:
            raise ValueError("Episode counts and evaluation interval must be positive")
        if len(self.seeds) < 1 or self.symbols < 2 or self.hidden_size < 1:
            raise ValueError("At least one seed, two symbols, and positive hidden size required")
        if self.learning_rate <= 0 or not 0 < self.baseline_rate <= 1:
            raise ValueError("Invalid learning rate or baseline rate")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu, or cuda")

    def to_dict(self) -> dict[str, object]:
        result = asdict(self)
        result["seeds"] = list(self.seeds)
        return result

    @classmethod
    def quick(cls) -> "ExperimentConfig":
        return cls(episodes=2_000, seeds=(11, 23, 37), eval_episodes=500, eval_interval=100)


def load_config(path: Path) -> ExperimentConfig:
    """Load a complete JSON configuration and apply the dataclass constraints."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Experiment configuration must be a JSON object")
    expected = {
        "episodes",
        "seeds",
        "symbols",
        "hidden_size",
        "learning_rate",
        "baseline_rate",
        "eval_episodes",
        "eval_interval",
        "device",
    }
    missing = expected - payload.keys()
    unknown = payload.keys() - expected
    if missing or unknown:
        raise ValueError(
            f"Invalid config keys; missing={sorted(missing)}, unknown={sorted(unknown)}"
        )
    if not isinstance(payload["seeds"], list):
        raise ValueError("Configuration seeds must be a JSON array")
    try:
        return ExperimentConfig(
            episodes=int(payload["episodes"]),
            seeds=tuple(int(seed) for seed in payload["seeds"]),
            symbols=int(payload["symbols"]),
            hidden_size=int(payload["hidden_size"]),
            learning_rate=float(payload["learning_rate"]),
            baseline_rate=float(payload["baseline_rate"]),
            eval_episodes=int(payload["eval_episodes"]),
            eval_interval=int(payload["eval_interval"]),
            device=str(payload["device"]),
        )
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid experiment configuration in {path}: {error}") from error
