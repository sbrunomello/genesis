"""Deterministic byte-level BPE tokenizer trained from supplied text."""

from __future__ import annotations

import json
from pathlib import Path


class ByteBPE:
    """Small, dependency-free byte BPE; byte fallback preserves all Unicode text."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = merges or []
        self._merge_ids = {pair: 256 + index for index, pair in enumerate(self.merges)}

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges)

    def train(self, texts: list[str], vocab_size: int) -> None:
        if vocab_size < 256 or not texts or any(not isinstance(text, str) for text in texts):
            raise ValueError("BPE requires text and vocab_size >= 256")
        sequences = [list(text.encode("utf-8")) for text in texts]
        merges: list[tuple[int, int]] = []
        for _ in range(vocab_size - 256):
            counts: dict[tuple[int, int], int] = {}
            for sequence in sequences:
                for pair in zip(sequence, sequence[1:], strict=False):
                    counts[pair] = counts.get(pair, 0) + 1
            if not counts:
                break
            pair = min(counts, key=lambda value: (-counts[value], value))
            token = 256 + len(merges)
            sequences = [self._replace(sequence, pair, token) for sequence in sequences]
            merges.append(pair)
        self.merges = merges
        self._merge_ids = {pair: 256 + index for index, pair in enumerate(merges)}

    @staticmethod
    def _replace(sequence: list[int], pair: tuple[int, int], token: int) -> list[int]:
        output: list[int] = []
        index = 0
        while index < len(sequence):
            if index + 1 < len(sequence) and (sequence[index], sequence[index + 1]) == pair:
                output.append(token)
                index += 2
            else:
                output.append(sequence[index])
                index += 1
        return output

    def encode(self, text: str) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for index, pair in enumerate(self.merges):
            tokens = self._replace(tokens, pair, 256 + index)
        return tokens

    def decode(self, token_ids: list[int]) -> str:
        expanded: list[int] = []
        for token in token_ids:
            if token < 0 or token >= self.vocab_size:
                raise ValueError(f"token id {token} outside tokenizer vocabulary")
            stack = [token]
            while stack:
                item = stack.pop()
                if item < 256:
                    expanded.append(item)
                else:
                    left, right = self.merges[item - 256]
                    stack.extend((right, left))
        return bytes(expanded).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"format_version": 1, "merges": self.merges}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteBPE:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format_version") != 1:
            raise ValueError("unsupported tokenizer format")
        return cls([tuple(pair) for pair in payload["merges"]])
