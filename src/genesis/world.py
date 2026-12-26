"""Minimal stimulus world; receiver observations never contain stimulus state."""

import torch


def sample_stimuli(count: int, stimuli: int, generator: torch.Generator) -> torch.Tensor:
    """Draw equiprobable independent stimuli from the environment RNG."""
    return torch.randint(stimuli, (count,), generator=generator)


def one_hot(indices: torch.Tensor, size: int) -> torch.Tensor:
    return torch.nn.functional.one_hot(indices, num_classes=size).to(dtype=torch.float32)
