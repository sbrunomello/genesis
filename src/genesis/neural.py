"""Small independently parameterized PyTorch policies."""

from typing import cast

import torch
from torch import nn


class Sender(nn.Module):
    """Maps a one-hot stimulus to a categorical message distribution."""

    def __init__(self, stimuli: int, symbols: int, hidden_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(stimuli, hidden_size), nn.Tanh(), nn.Linear(hidden_size, symbols)
        )

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(observation))


class Receiver(nn.Module):
    """Maps a one-hot message to a categorical answer distribution."""

    def __init__(self, symbols: int, answers: int, hidden_size: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(symbols, hidden_size), nn.Tanh(), nn.Linear(hidden_size, answers)
        )

    def forward(self, message: torch.Tensor) -> torch.Tensor:
        return cast(torch.Tensor, self.network(message))
