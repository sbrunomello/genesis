"""Small decoder-only language model and training utilities for Genesis LM."""

from __future__ import annotations

import ctypes
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocab_size: int
    width: int = 64
    heads: int = 4
    layers: int = 2
    context_length: int = 128
    feedforward_width: int = 128
    dropout: float = 0.1

    def __post_init__(self) -> None:
        if self.vocab_size < 8 or self.width < 1 or self.heads < 1 or self.width % self.heads:
            raise ValueError("vocab_size >= 8 and width divisible by positive heads required")
        if self.layers < 1 or self.context_length < 2 or self.feedforward_width < 1:
            raise ValueError("layers, context length, and feedforward width must be positive")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


MODEL_PROFILES: dict[str, tuple[int, int, int, int, int]] = {
    "smoke": (16, 1, 1, 32, 32),
    "development": (32, 4, 2, 64, 64),
    "research": (256, 8, 6, 256, 1152),
}


def model_config_for_profile(
    vocab_size: int,
    profile: str,
    *,
    width: int | None = None,
    heads: int | None = None,
    layers: int | None = None,
    context_length: int | None = None,
    feedforward_width: int | None = None,
    dropout: float = 0.1,
) -> ModelConfig:
    """Resolve a validated architecture profile with optional explicit overrides."""
    if profile not in MODEL_PROFILES:
        raise ValueError(f"unknown model profile: {profile}")
    profile_values = MODEL_PROFILES[profile]
    return ModelConfig(
        vocab_size=vocab_size,
        width=width if width is not None else profile_values[0],
        heads=heads if heads is not None else profile_values[1],
        layers=layers if layers is not None else profile_values[2],
        context_length=context_length if context_length is not None else profile_values[3],
        feedforward_width=feedforward_width if feedforward_width is not None else profile_values[4],
        dropout=dropout,
    )


def process_memory_metrics() -> dict[str, int | None]:
    """Report Windows process working set using the standard-library Win32 binding."""
    if sys.platform != "win32":
        return {"process_peak_working_set_bytes": None, "process_working_set_bytes": None}

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("page_fault_count", ctypes.c_ulong),
            ("peak_working_set_size", ctypes.c_size_t),
            ("working_set_size", ctypes.c_size_t),
            ("quota_peak_paged_pool_usage", ctypes.c_size_t),
            ("quota_paged_pool_usage", ctypes.c_size_t),
            ("quota_peak_non_paged_pool_usage", ctypes.c_size_t),
            ("quota_non_paged_pool_usage", ctypes.c_size_t),
            ("pagefile_usage", ctypes.c_size_t),
            ("peak_pagefile_usage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    windows_dlls = getattr(ctypes, "windll")  # noqa: B009 -- present only on Windows.
    kernel32 = windows_dlls.kernel32
    psapi = windows_dlls.psapi
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ProcessMemoryCounters),
        ctypes.c_ulong,
    )
    psapi.GetProcessMemoryInfo.restype = ctypes.c_int
    succeeded = psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    if not succeeded:
        return {"process_peak_working_set_bytes": None, "process_working_set_bytes": None}
    return {
        "process_peak_working_set_bytes": int(counters.peak_working_set_size),
        "process_working_set_bytes": int(counters.working_set_size),
    }


class CausalBlock(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.width)
        self.attention = nn.MultiheadAttention(
            config.width, config.heads, dropout=config.dropout, batch_first=True
        )
        self.feedforward_norm = nn.LayerNorm(config.width)
        self.feedforward = nn.Sequential(
            nn.Linear(config.width, config.feedforward_width),
            nn.GELU(),
            nn.Linear(config.feedforward_width, config.width),
            nn.Dropout(config.dropout),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        length = values.shape[1]
        mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=values.device), diagonal=1
        )
        normalized = self.attention_norm(values)
        attended = self.attention(
            normalized, normalized, normalized, attn_mask=mask, need_weights=False
        )[0]
        values = values + attended
        return cast(torch.Tensor, values + self.feedforward(self.feedforward_norm(values)))


class GenesisLM(nn.Module):
    """Autoregressive transformer with learned absolute positions."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.width)
        self.position_embedding = nn.Embedding(config.context_length, config.width)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(CausalBlock(config) for _ in range(config.layers))
        self.final_norm = nn.LayerNorm(config.width)
        self.output = nn.Linear(config.width, config.vocab_size, bias=False)
        self.output.weight = self.token_embedding.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 2 or token_ids.shape[1] > self.config.context_length:
            raise ValueError("input must be [batch, length] within configured context length")
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        values = self.dropout(self.token_embedding(token_ids) + self.position_embedding(positions))
        for block in self.blocks:
            values = block(values)
        return cast(torch.Tensor, self.output(self.final_norm(values)))

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if max_new_tokens < 0 or temperature <= 0 or (top_k is not None and top_k < 1):
            raise ValueError("invalid generation settings")
        self.eval()
        output = input_ids
        for _ in range(max_new_tokens):
            context = output[:, -self.config.context_length :]
            logits = self(context)[:, -1, :] / temperature
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.shape[-1]))
                logits[logits < values[:, [-1]]] = -torch.inf
            probabilities = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probabilities, 1, generator=generator)
            output = torch.cat((output, next_token), dim=1)
        return output


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def save_lm_checkpoint(
    path: Path,
    model: GenesisLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    metadata: dict[str, Any],
) -> None:
    """Atomically replace a checkpoint so interruption cannot truncate its predecessor."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format_version": 1,
            "model_config": asdict(model.config),
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": step,
            "metadata": metadata,
            "cpu_rng_state": torch.get_rng_state().tolist(),
            "cuda_rng_states": [state.tolist() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else [],
        },
        temporary,
    )
    temporary.replace(path)


def load_lm_checkpoint(
    path: Path,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    restore_rng: bool = False,
) -> tuple[GenesisLM, int, dict[str, Any]]:
    payload = torch.load(path, map_location=device, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported Genesis LM checkpoint")
    model = GenesisLM(ModelConfig(**payload["model_config"])).to(device)
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        torch.set_rng_state(torch.tensor(payload["cpu_rng_state"], dtype=torch.uint8))
        if device.type == "cuda" and payload["cuda_rng_states"]:
            torch.cuda.set_rng_state_all(
                [torch.tensor(state, dtype=torch.uint8) for state in payload["cuda_rng_states"]]
            )
    return model, int(payload["step"]), payload["metadata"]


def train_lm(
    model: GenesisLM,
    train_ids: list[int],
    validation_ids: list[int],
    steps: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
    device: torch.device,
    checkpoint: Path,
    log_path: Path,
    resume: bool = False,
    experiment_metadata: dict[str, Any] | None = None,
) -> dict[str, float | int | None]:
    if steps < 1 or batch_size < 1 or learning_rate <= 0:
        raise ValueError("steps, batch size, and learning rate must be positive")
    context = model.config.context_length
    if len(train_ids) <= context or len(validation_ids) <= context:
        raise ValueError("train and validation sequences must exceed context length")
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    start_step = 0
    prior_metadata: dict[str, Any] = {}
    if checkpoint.exists() and not resume:
        raise FileExistsError(
            f"checkpoint already exists; choose a new run path or pass resume: {checkpoint}"
        )
    if resume and checkpoint.exists():
        loaded_model, start_step, prior_metadata = load_lm_checkpoint(
            checkpoint, device, optimizer, restore_rng=True
        )
        if loaded_model.config != model.config:
            raise ValueError("checkpoint model configuration does not match the requested model")
        expected = {
            "seed": seed,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            **(experiment_metadata or {}),
        }
        mismatches = [key for key, value in expected.items() if prior_metadata.get(key) != value]
        if mismatches:
            raise ValueError(
                "checkpoint is incompatible with the requested continuation; "
                f"mismatched metadata: {', '.join(sorted(mismatches))}. "
                "Start a new experiment phase with a new checkpoint path."
            )
        model.load_state_dict(loaded_model.state_dict())
    model.to(device)
    train = torch.tensor(train_ids, dtype=torch.long, device=device)
    validation = torch.tensor(validation_ids, dtype=torch.long, device=device)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def batch(source: torch.Tensor, batch_seed: int) -> tuple[torch.Tensor, torch.Tensor]:
        rng = torch.Generator(device="cpu").manual_seed(batch_seed)
        starts = torch.tensor(
            torch.randint(source.numel() - context, (batch_size,), generator=rng).tolist(),
            device=device,
        )
        offsets = torch.arange(context, device=device)
        x = source[starts[:, None] + offsets]
        y = source[starts[:, None] + offsets + 1]
        return x, y

    last_loss = 0.0
    for step in range(start_step + 1, start_step + steps + 1):
        model.train()
        x, y = batch(train, seed + step)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        cast(Any, loss).backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_loss = float(loss.detach().cpu())
        if step == start_step + steps or step % max(1, steps // 10) == 0:
            model.eval()
            with torch.inference_mode():
                vx, vy = batch(validation, seed + step)
                validation_loss = float(
                    F.cross_entropy(
                        model(vx).reshape(-1, model.config.vocab_size), vy.reshape(-1)
                    ).cpu()
                )
            record = {"step": step, "training_loss": last_loss, "validation_loss": validation_loss}
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            save_lm_checkpoint(
                checkpoint,
                model,
                optimizer,
                step,
                {
                    "seed": seed,
                    "device": str(device),
                    "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                    "cuda_version": torch.version.cuda if device.type == "cuda" else None,
                    "steps_this_invocation": steps,
                    "batch_size": batch_size,
                    "learning_rate": learning_rate,
                    "total_steps": step,
                    "tokens_processed": int(prior_metadata.get("tokens_processed", 0))
                    + (step - start_step) * batch_size * context,
                    "training_seconds": float(prior_metadata.get("training_seconds", 0.0))
                    + time.perf_counter()
                    - started,
                    "torch_version": str(torch.__version__),
                    "python_version": sys.version,
                    "platform": platform.platform(),
                    "model_config": asdict(model.config),
                    **(experiment_metadata or {}),
                },
            )
    elapsed = time.perf_counter() - started
    tokens_this_run = steps * batch_size * context
    result: dict[str, float | int | None] = {
        "training_loss": last_loss,
        "training_seconds": elapsed,
        "tokens_processed": tokens_this_run,
        "tokens_per_second": tokens_this_run / elapsed,
    }
    total_tokens_processed = int(prior_metadata.get("tokens_processed", 0)) + tokens_this_run
    total_training_seconds = float(prior_metadata.get("training_seconds", 0.0)) + elapsed
    result.update(process_memory_metrics())
    result["cuda_peak_allocated_bytes"] = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    save_lm_checkpoint(
        checkpoint,
        model,
        optimizer,
        start_step + steps,
        {
            "seed": seed,
            "device": str(device),
            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda if device.type == "cuda" else None,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "torch_version": str(torch.__version__),
            "python_version": sys.version,
            "platform": platform.platform(),
            "model_config": asdict(model.config),
            **(experiment_metadata or {}),
            "total_steps": start_step + steps,
            "tokens_processed": total_tokens_processed,
            "training_seconds": total_training_seconds,
            "training_loss": result["training_loss"],
            "latest_invocation_training_seconds": elapsed,
            "process_peak_working_set_bytes": result["process_peak_working_set_bytes"],
            "process_working_set_bytes": result["process_working_set_bytes"],
            "cuda_peak_allocated_bytes": result["cuda_peak_allocated_bytes"],
        },
    )
    return result
