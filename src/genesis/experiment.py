"""E01 training, controls, evaluation, and scientific metrics."""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.distributions import Categorical

from genesis.checkpoint import save_checkpoint
from genesis.config import ExperimentConfig
from genesis.neural import Receiver, Sender
from genesis.world import one_hot, sample_stimuli

Group = Literal[
    "no_communication", "random_communication", "learned_communication", "predefined_protocol"
]
GROUPS: tuple[Group, ...] = (
    "no_communication",
    "random_communication",
    "learned_communication",
    "predefined_protocol",
)


@dataclass(slots=True)
class GroupResult:
    group: str
    seed: int
    accuracy: float
    mean_reward: float
    episodes: int
    symbols: list[int]
    association: list[list[int]]
    mutual_information_bits: float
    parameter_count: int
    training_seconds: float
    inference_latency_us: float
    peak_memory_bytes: int | None
    learning_curve: list[dict[str, float | int]]
    episode_trace: list[dict[str, int | bool]]
    causal_accuracy: float | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable in this PyTorch installation")
    return torch.device(requested)


def seed_everything(seed: int) -> torch.Generator:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return generator


def _sample(logits: torch.Tensor, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    distribution = Categorical(logits=logits)
    # Sampling on CPU keeps a single reproducible RNG implementation for CPU and CUDA.
    choices = torch.multinomial(distribution.probs.detach().cpu(), 1, generator=generator).squeeze(
        1
    )
    return choices, distribution.log_prob(choices.to(logits.device))  # type: ignore[no-untyped-call]


def _mutual_information(table: np.ndarray) -> float:
    joint = table / max(1, int(table.sum()))
    px = joint.sum(axis=1, keepdims=True)
    py = joint.sum(axis=0, keepdims=True)
    expected = px @ py
    mask = joint > 0
    return float(np.sum(joint[mask] * np.log2(joint[mask] / expected[mask])))


def _evaluate(
    group: Group,
    sender: Sender,
    receiver: Receiver,
    count: int,
    symbols: int,
    seed: int,
    device: torch.device,
    *,
    intervene: Literal["none", "shuffle", "replace"] = "none",
    include_trace: bool = False,
) -> tuple[float, list[int], np.ndarray, float, list[dict[str, int | bool]]]:
    generator = seed_everything(seed)
    sender.eval()
    receiver.eval()
    stimulus = sample_stimuli(count, 4, generator)
    with torch.inference_mode():
        if group == "predefined_protocol":
            message = stimulus.remainder(symbols)
        elif group == "no_communication":
            message = torch.zeros(count, dtype=torch.long)
        elif group == "random_communication":
            message = torch.randint(symbols, (count,), generator=generator)
        else:
            logits = sender(one_hot(stimulus, 4).to(device))
            message, _ = _sample(logits.cpu(), generator)
        if intervene == "shuffle":
            message = message[torch.randperm(count, generator=generator)]
        elif intervene == "replace":
            message = torch.randint(symbols, (count,), generator=generator)
        if group == "predefined_protocol":
            answer = message
        else:
            answer = receiver(one_hot(message, symbols).to(device)).argmax(dim=-1).cpu()
    correct = answer.eq(stimulus)
    table = np.zeros((4, symbols), dtype=np.int64)
    np.add.at(table, (stimulus.numpy(), message.numpy()), 1)
    score = float(correct.float().mean())
    trace: list[dict[str, int | bool]] = []
    if include_trace:
        trace = [
            {"stimulus": x, "message": m, "answer": a, "correct": ok}
            for x, m, a, ok in zip(
                stimulus.tolist(), message.tolist(), answer.tolist(), correct.tolist(), strict=True
            )
        ]
    return score, np.bincount(message.numpy(), minlength=symbols).tolist(), table, score, trace


def run_seed(
    config: ExperimentConfig,
    seed: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
) -> list[GroupResult]:
    generator = seed_everything(seed)
    sender = Sender(4, config.symbols, config.hidden_size).to(device)
    receiver = Receiver(config.symbols, 4, config.hidden_size).to(device)
    sender_optimizer = torch.optim.Adam(sender.parameters(), lr=config.learning_rate)
    receiver_optimizer = torch.optim.Adam(receiver.parameters(), lr=config.learning_rate)
    curve: list[dict[str, float | int]] = []
    baseline = 0.25
    started = time.perf_counter()
    batch_size = 128
    for offset in range(0, config.episodes, batch_size):
        size = min(batch_size, config.episodes - offset)
        stimuli = sample_stimuli(size, 4, generator)
        sender_logits = sender(one_hot(stimuli, 4).to(device))
        messages, sender_log_prob = _sample(sender_logits, generator)
        receiver_logits = receiver(one_hot(messages, config.symbols).to(device))
        answers, receiver_log_prob = _sample(receiver_logits, generator)
        batch_rewards = answers.eq(stimuli.to(device)).float()
        mean_reward = float(batch_rewards.mean().item())
        advantage = batch_rewards - baseline
        loss = -(advantage.detach() * (sender_log_prob + receiver_log_prob)).mean()
        sender_optimizer.zero_grad(set_to_none=True)
        receiver_optimizer.zero_grad(set_to_none=True)
        loss.backward()  # type: ignore[no-untyped-call]
        sender_optimizer.step()
        receiver_optimizer.step()
        baseline = (1 - config.baseline_rate) * baseline + config.baseline_rate * mean_reward
        if (offset + size) % config.eval_interval < size or offset + size == config.episodes:
            accuracy, _, _, _, _ = _evaluate(
                "learned_communication",
                sender,
                receiver,
                config.eval_episodes,
                config.symbols,
                seed + 100_000 + offset,
                device,
            )
            curve.append({"episode": offset + size, "accuracy": accuracy})
    training_seconds = time.perf_counter() - started
    if checkpoint_path is not None:
        save_checkpoint(
            checkpoint_path,
            sender,
            receiver,
            {
                "stimuli": 4,
                "symbols": config.symbols,
                "hidden_size": config.hidden_size,
                "seed": seed,
                "episodes": config.episodes,
                "learning_rate": config.learning_rate,
            },
        )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_memory = torch.cuda.max_memory_allocated(device)
    else:
        peak_memory = None

    results: list[GroupResult] = []
    for group in GROUPS:
        model_sender = (
            sender
            if group == "learned_communication"
            else Sender(4, config.symbols, config.hidden_size).to(device)
        )
        model_receiver = (
            receiver
            if group == "learned_communication"
            else Receiver(config.symbols, 4, config.hidden_size).to(device)
        )
        if group != "learned_communication":
            model_sender.eval()
            model_receiver.eval()
        started_eval = time.perf_counter()
        accuracy, frequencies, table, reward, episode_trace = _evaluate(
            group,
            model_sender,
            model_receiver,
            config.eval_episodes,
            config.symbols,
            seed + 200_000,
            device,
            include_trace=True,
        )
        elapsed = time.perf_counter() - started_eval
        causal_accuracy = None
        if group == "learned_communication":
            causal_accuracy, _, _, _, _ = _evaluate(
                group,
                model_sender,
                model_receiver,
                config.eval_episodes,
                config.symbols,
                seed + 200_000,
                device,
                intervene="shuffle",
            )
        params = sum(
            p.numel()
            for model in (model_sender, model_receiver)
            for p in model.parameters()
            if p.requires_grad
        )
        results.append(
            GroupResult(
                group=group,
                seed=seed,
                accuracy=accuracy,
                mean_reward=reward,
                episodes=config.episodes,
                symbols=frequencies,
                association=table.tolist(),
                mutual_information_bits=_mutual_information(table),
                parameter_count=params,
                training_seconds=training_seconds if group == "learned_communication" else 0.0,
                inference_latency_us=elapsed * 1_000_000 / config.eval_episodes,
                peak_memory_bytes=peak_memory,
                learning_curve=curve if group == "learned_communication" else [],
                episode_trace=episode_trace,
                causal_accuracy=causal_accuracy,
            )
        )
    return results


def evaluate_pair(
    sender: Sender,
    receiver: Receiver,
    count: int,
    symbols: int,
    seed: int,
    device: torch.device,
    *,
    intervene: Literal["none", "shuffle", "replace"] = "none",
) -> dict[str, object]:
    accuracy, frequencies, table, _, _ = _evaluate(
        "learned_communication", sender, receiver, count, symbols, seed, device, intervene=intervene
    )
    return {
        "accuracy": accuracy,
        "message_counts": frequencies,
        "stimulus_message_counts": table.tolist(),
        "mutual_information_bits": _mutual_information(table),
        "episodes": count,
        "intervention": intervene,
    }
