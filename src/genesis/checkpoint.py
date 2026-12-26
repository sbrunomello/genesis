"""Versioned state-dict checkpoint support for the learned pair."""

import os
import uuid
from pathlib import Path

import torch

from genesis.neural import Receiver, Sender


def save_checkpoint(
    path: Path, sender: Sender, receiver: Receiver, metadata: dict[str, object]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(
            {
                "format_version": 1,
                "sender": sender.state_dict(),
                "receiver": receiver.state_dict(),
                "metadata": metadata,
            },
            temporary,
        )
        # Creating a hard link publishes atomically and fails if a same-name run exists.
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checkpoint(
    path: Path, map_location: torch.device
) -> tuple[Sender, Receiver, dict[str, object]]:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("format_version") != 1:
        raise ValueError("Unsupported or malformed Genesis checkpoint")
    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint metadata must be a mapping")
    sender = Sender(
        int(metadata["stimuli"]), int(metadata["symbols"]), int(metadata["hidden_size"])
    )
    receiver = Receiver(
        int(metadata["symbols"]), int(metadata["stimuli"]), int(metadata["hidden_size"])
    )
    sender.load_state_dict(payload["sender"])
    receiver.load_state_dict(payload["receiver"])
    return sender.to(map_location), receiver.to(map_location), metadata
