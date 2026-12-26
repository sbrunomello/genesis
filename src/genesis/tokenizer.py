"""Deterministic byte-level BPE tokenizer trained from supplied text."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ByteBPE:
    """Small, dependency-free byte BPE; byte fallback preserves all Unicode text."""

    def __init__(self, merges: list[tuple[int, int]] | None = None) -> None:
        self.merges = merges or []

    @property
    def special_token_ids(self) -> dict[str, int]:
        first_id = 256 + len(self.merges)
        return {
            "<pad>": first_id,
            "<bos>": first_id + 1,
            "<eos>": first_id + 2,
            "<unk>": first_id + 3,
        }

    @property
    def vocab_size(self) -> int:
        return 256 + len(self.merges) + len(self.special_token_ids)

    def train(self, texts: list[str], vocab_size: int) -> None:
        if vocab_size < 260 or not texts or any(not isinstance(text, str) for text in texts):
            raise ValueError("BPE requires text and vocab_size >= 260")
        sequences = [list(text.encode("utf-8")) for text in texts]
        merges: list[tuple[int, int]] = []
        for _ in range(vocab_size - 260):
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

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        tokens = list(text.encode("utf-8"))
        for index, pair in enumerate(self.merges):
            tokens = self._replace(tokens, pair, 256 + index)
        if add_bos:
            tokens.insert(0, self.special_token_ids["<bos>"])
        if add_eos:
            tokens.append(self.special_token_ids["<eos>"])
        return tokens

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        expanded: list[int] = []
        decoded: list[str] = []
        for token in token_ids:
            if token < 0 or token >= self.vocab_size:
                raise ValueError(f"token id {token} outside tokenizer vocabulary")
            special_name = next(
                (
                    name
                    for name, special_id in self.special_token_ids.items()
                    if token == special_id
                ),
                None,
            )
            if special_name is not None:
                if expanded:
                    decoded.append(bytes(expanded).decode("utf-8", errors="replace"))
                    expanded = []
                if not skip_special_tokens:
                    decoded.append(special_name)
                continue
            stack = [token]
            while stack:
                item = stack.pop()
                if item < 256:
                    expanded.append(item)
                else:
                    left, right = self.merges[item - 256]
                    stack.extend((right, left))
        if expanded:
            decoded.append(bytes(expanded).decode("utf-8", errors="replace"))
        return "".join(decoded)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format_version": 2,
            "merges": self.merges,
            "special_tokens": list(self.special_token_ids),
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload), encoding="utf-8")
        temporary.replace(path)

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            {
                "format_version": 2,
                "merges": self.merges,
                "special_tokens": list(self.special_token_ids),
            },
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @classmethod
    def load(cls, path: Path) -> ByteBPE:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("format_version") != 2:
            raise ValueError("unsupported tokenizer format")
        if payload.get("special_tokens") != ["<pad>", "<bos>", "<eos>", "<unk>"]:
            raise ValueError("tokenizer special-token mapping is malformed")
        return cls([tuple(pair) for pair in payload["merges"]])


def cache_tokenized_splits(
    dataset_directory: Path, tokenizer: ByteBPE, cache_directory: Path
) -> dict[str, int]:
    """Tokenize documents after splitting and atomically write fingerprinted local caches."""
    manifest_path = dataset_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dataset_fingerprint = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    cache_directory.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split in ("train", "validation", "test"):
        source_path = dataset_directory / f"{split}.jsonl"
        documents = [
            json.loads(line) for line in source_path.read_text(encoding="utf-8").splitlines()
        ]
        token_ids = [
            token
            for document in documents
            for token in tokenizer.encode(document["text"], add_eos=True)
        ]
        payload = {
            "format_version": 1,
            "dataset_id": manifest["dataset_id"],
            "dataset_sha256": dataset_fingerprint,
            "tokenizer_sha256": tokenizer.fingerprint,
            "split": split,
            "document_ids": [document["document_id"] for document in documents],
            "token_ids": token_ids,
        }
        path = cache_directory / f"{split}.tokens.json"
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        temporary.replace(path)
        counts[split] = len(token_ids)
    return counts


def load_tokenized_split(
    dataset_directory: Path,
    tokenizer: ByteBPE,
    cache_directory: Path,
    split: str,
) -> list[int]:
    if split not in {"train", "validation", "test"}:
        raise ValueError("split must be train, validation, or test")
    manifest_path = dataset_directory / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = cache_directory / f"{split}.tokens.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    expected_dataset_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    if (
        payload.get("format_version") != 1
        or payload.get("dataset_id") != manifest["dataset_id"]
        or payload.get("dataset_sha256") != expected_dataset_hash
        or payload.get("tokenizer_sha256") != tokenizer.fingerprint
        or payload.get("split") != split
    ):
        raise ValueError("token cache does not match the dataset, split, or tokenizer")
    return [int(token) for token in payload["token_ids"]]
