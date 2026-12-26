"""Command-line interface for local E01 research."""

import argparse
import hashlib
import json
import logging
import platform
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch

from genesis import __version__
from genesis.checkpoint import load_checkpoint
from genesis.cognition import (
    MODEL_PROFILES,
    GenesisLM,
    load_lm_checkpoint,
    model_config_for_profile,
    parameter_count,
    process_memory_metrics,
    train_lm,
)
from genesis.config import ExperimentConfig, load_config
from genesis.experiment import GroupResult, evaluate_pair, resolve_device, run_seed, seed_everything
from genesis.individual import IndividualStore
from genesis.knowledge import (
    STARTER_DOCUMENTS,
    STARTER_KNOWLEDGE_PROBES,
    load_documents_jsonl,
    load_knowledge_probes_jsonl,
    write_dataset,
)
from genesis.report import generate_lm_report, generate_report
from genesis.telemetry import persist, read_results
from genesis.tokenizer import ByteBPE, cache_tokenized_splits, load_tokenized_split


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


def _validate_checkpoint_tokenizer(
    tokenizer_path: Path, tokenizer: ByteBPE, metadata: dict[str, Any]
) -> None:
    """Require exact checkpoint tokenizer identity; vocabulary size alone is ambiguous."""
    expected_file_hash = metadata.get("tokenizer_sha256")
    expected_fingerprint = metadata.get("tokenizer_fingerprint")
    if expected_file_hash is None and expected_fingerprint is None:
        raise ValueError(
            "checkpoint lacks tokenizer identity metadata; exact compatibility cannot be verified"
        )
    if expected_file_hash is not None:
        actual = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if actual != expected_file_hash:
            raise ValueError("tokenizer file SHA-256 does not match checkpoint metadata")
    if expected_fingerprint is not None and tokenizer.fingerprint != expected_fingerprint:
        raise ValueError("tokenizer content fingerprint does not match checkpoint metadata")


def _write_e02_loss_plot(record: dict[str, object], output: Path) -> None:
    """Write a scalable, dependency-free plot of the held-out loss comparison."""
    labels = ("Random", "Trained", "Train unigram")
    values = tuple(
        cast(float, record[key])
        for key in ("random_test_loss", "trained_test_loss", "unigram_test_loss")
    )
    width, height = 1200, 720
    left, top, right = 220, 120, 1060
    max_value = max(values) * 1.08
    bar_height, gap = 96, 56
    colors = ("#8b9bb4", "#2878b5", "#d98c2b")
    bars: list[str] = []
    for index, (label, value, color) in enumerate(zip(labels, values, colors, strict=True)):
        y = top + index * (bar_height + gap)
        bar_width = (right - left) * value / max_value
        bars.extend(
            (
                f'<text x="{left - 22}" y="{y + bar_height // 2 + 10}" '
                f'text-anchor="end" font-size="30">{label}</text>',
                f'<rect x="{left}" y="{y}" width="{bar_width:.1f}" '
                f'height="{bar_height}" rx="12" fill="{color}"/>',
                f'<text x="{left + bar_width + 16:.1f}" y="{y + bar_height // 2 + 10}" '
                f'font-size="30">{value:.3f}</text>',
            )
        )
    svg = "\n".join(
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}" role="img" '
            'aria-labelledby="title description">',
            '<title id="title">E02 held-out next-token loss</title>',
            '<desc id="description">Measured loss on the untouched test split for random, '
            "trained, and smoothed training-token unigram baselines.</desc>",
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<text x="600" y="62" text-anchor="middle" font-size="38" '
            'font-family="sans-serif" font-weight="600">E02 held-out next-token loss</text>',
            '<text x="600" y="105" text-anchor="middle" font-size="22" '
            'font-family="sans-serif" fill="#444">Lower is better · untouched test split</text>',
            '<line x1="220" y1="580" x2="1060" y2="580" stroke="#555" stroke-width="2"/>',
            *bars,
            '<text x="640" y="660" text-anchor="middle" font-size="26" '
            'font-family="sans-serif">Cross-entropy loss (nats per token)</text>',
            "</svg>",
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg + "\n", encoding="utf-8")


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
    data = commands.add_parser(
        "prepare-data", help="write the original starter corpus and split manifest"
    )
    data.add_argument("--output", type=Path, default=Path("results/datasets/starter"))
    data.add_argument("--input", type=Path, help="import JSONL documents with explicit provenance")
    data.add_argument(
        "--knowledge-input", type=Path, help="import a separate JSONL knowledge-test corpus"
    )
    data.add_argument("--dataset-id", help="versioned ID for an imported corpus")
    tok = commands.add_parser(
        "train-tokenizer", help="train a byte BPE tokenizer on training documents"
    )
    tok.add_argument("--dataset", type=Path, default=Path("results/datasets/starter"))
    tok.add_argument("--output", type=Path, default=Path("results/tokenizer.json"))
    tok.add_argument("--vocab-size", type=int, default=320)
    tok.add_argument("--cache-dir", type=Path, default=Path("results/datasets/tokenized"))
    inspect = commands.add_parser("lm-inspect", help="inspect a Genesis LM configuration")
    inspect.add_argument("--vocab-size", type=int, default=320)
    inspect.add_argument("--profile", choices=tuple(MODEL_PROFILES), default="smoke")
    inspect.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    inspect.add_argument("--batch-size", type=int, default=8)
    train = commands.add_parser("lm-train", help="pretrain Genesis LM from random weights")
    train.add_argument("--dataset", type=Path, default=Path("results/datasets/starter"))
    train.add_argument("--tokenizer", type=Path, default=Path("results/tokenizer.json"))
    train.add_argument("--cache-dir", type=Path, default=Path("results/datasets/tokenized"))
    train.add_argument("--checkpoint", type=Path, default=Path("results/checkpoints/genesis-lm.pt"))
    train.add_argument("--log", type=Path, default=Path("results/e02-training.jsonl"))
    train.add_argument("--result", type=Path, default=Path("results/e02-training-result.json"))
    train.add_argument("--steps", type=int, default=100)
    train.add_argument("--batch-size", type=int, default=8)
    train.add_argument("--seed", type=int, default=17)
    train.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--profile", choices=tuple(MODEL_PROFILES), default="development")
    train.add_argument("--learning-rate", type=float, default=0.001)
    train.add_argument("--width", type=int)
    train.add_argument("--heads", type=int)
    train.add_argument("--layers", type=int)
    train.add_argument("--context-length", type=int)
    train.add_argument("--feedforward-width", type=int)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--resume", action="store_true")
    generate = commands.add_parser("lm-generate", help="generate text from a Genesis LM checkpoint")
    generate.add_argument("checkpoint", type=Path)
    generate.add_argument("--tokenizer", type=Path, default=Path("results/tokenizer.json"))
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--tokens", type=int, default=40)
    generate.add_argument("--temperature", type=float, default=0.8)
    generate.add_argument("--top-k", type=int, default=20)
    evaluation = commands.add_parser(
        "lm-evaluate", help="compare random initialization and a trained checkpoint"
    )
    evaluation.add_argument("checkpoint", type=Path)
    evaluation.add_argument("--dataset", type=Path, default=Path("results/datasets/starter"))
    evaluation.add_argument("--tokenizer", type=Path, default=Path("results/tokenizer.json"))
    evaluation.add_argument("--cache-dir", type=Path, default=Path("results/datasets/tokenized"))
    evaluation.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    evaluation.add_argument("--output", type=Path, default=Path("results/e02-evaluation.json"))
    evaluation.add_argument("--plot", type=Path, default=Path("results/e02-test-loss.svg"))
    lm_report = commands.add_parser("lm-report", help="render a standalone E02 HTML report")
    lm_report.add_argument("--evaluation", type=Path, default=Path("results/e02-evaluation.json"))
    lm_report.add_argument("--training-log", type=Path, default=Path("results/e02-training.jsonl"))
    lm_report.add_argument("--memory-results", type=Path)
    lm_report.add_argument("--output", type=Path, default=Path("results/e02-report.html"))
    people = commands.add_parser(
        "individual", help="create/list individuals or manage private memories"
    )
    people.add_argument("action", choices=("create", "list", "remember", "recall"))
    people.add_argument("--database", type=Path, default=Path("results/individuals.sqlite3"))
    people.add_argument("--id")
    people.add_argument("--name")
    people.add_argument("--text")
    people.add_argument("--source", default="researcher-provided")
    people.add_argument("--temperature", type=float, default=0.8)
    people.add_argument("--top-k", type=int, default=20)
    people.add_argument("--tokens", type=int, default=40)
    chat = commands.add_parser("chat", help="interact with one individual in the terminal")
    chat.add_argument("--id", required=True)
    chat.add_argument("--database", type=Path, default=Path("results/individuals.sqlite3"))
    chat.add_argument("--checkpoint", type=Path, default=Path("results/checkpoints/genesis-lm.pt"))
    chat.add_argument("--tokenizer", type=Path, default=Path("results/tokenizer.json"))
    chat.add_argument("--tokens", type=int, default=40)
    chat.add_argument("--temperature", type=float, default=0.8)
    chat.add_argument("--top-k", type=int, default=20)
    memory_eval = commands.add_parser(
        "e02-memory", help="run the controlled two-individual memory experiment"
    )
    memory_eval.add_argument(
        "--database", type=Path, default=Path("results/e02-memory-run.sqlite3")
    )
    memory_eval.add_argument(
        "--checkpoint", type=Path, default=Path("results/checkpoints/genesis-lm.pt")
    )
    memory_eval.add_argument("--tokenizer", type=Path, default=Path("results/tokenizer.json"))
    memory_eval.add_argument("--seed", type=int, default=29)
    memory_eval.add_argument("--temperature", type=float, default=0.8)
    memory_eval.add_argument("--top-k", type=int, default=20)
    memory_eval.add_argument("--tokens", type=int, default=28)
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
    if args.command == "prepare-data":
        documents = (
            load_documents_jsonl(args.input) if args.input is not None else list(STARTER_DOCUMENTS)
        )
        knowledge_probes = (
            load_knowledge_probes_jsonl(args.knowledge_input)
            if args.knowledge_input is not None
            else list(STARTER_KNOWLEDGE_PROBES)
            if args.input is None
            else []
        )
        dataset_id = args.dataset_id or (
            f"import-{hashlib.sha256(args.input.read_bytes()).hexdigest()[:12]}"
            if args.input is not None
            else "genesis-starter-2"
        )
        print(
            json.dumps(
                write_dataset(
                    args.output, documents, dataset_id=dataset_id, knowledge_probes=knowledge_probes
                ),
                indent=2,
            )
        )
        return
    if args.command == "train-tokenizer":
        training_rows = [
            json.loads(line)
            for line in (args.dataset / "train.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        tokenizer = ByteBPE()
        tokenizer.train([item["text"] for item in training_rows], args.vocab_size)
        tokenizer.save(args.output)
        token_counts = cache_tokenized_splits(args.dataset, tokenizer, args.cache_dir)
        print(
            json.dumps(
                {
                    "vocab_size": tokenizer.vocab_size,
                    "path": str(args.output),
                    "cached_token_counts": token_counts,
                }
            )
        )
        return
    if args.command == "lm-inspect":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch environment")
        if args.batch_size < 1:
            raise ValueError("batch size must be positive")
        lm_config = model_config_for_profile(args.vocab_size, args.profile)
        device = torch.device(args.device)
        model = GenesisLM(lm_config).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        sample = (
            torch.arange(args.batch_size * lm_config.context_length, device=device).reshape(
                args.batch_size, lm_config.context_length
            )
            % lm_config.vocab_size
        )
        targets = torch.roll(sample, shifts=-1, dims=1)
        logits = model(sample)
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, lm_config.vocab_size), targets.reshape(-1)
        )
        cast(Any, loss).backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        print(
            json.dumps(
                {
                    "profile": args.profile,
                    "config": {
                        "vocab_size": lm_config.vocab_size,
                        "width": lm_config.width,
                        "heads": lm_config.heads,
                        "layers": lm_config.layers,
                        "context_length": lm_config.context_length,
                        "feedforward_width": lm_config.feedforward_width,
                        "dropout": lm_config.dropout,
                    },
                    "parameters": parameter_count(model),
                    "device": str(device),
                    "batch_size": args.batch_size,
                    "synthetic_step_loss": float(loss.detach().cpu()),
                    "training_step_peak_cuda_allocated_bytes": (
                        int(torch.cuda.max_memory_allocated(device))
                        if device.type == "cuda"
                        else None
                    ),
                    **process_memory_metrics(),
                },
                indent=2,
            )
        )
        return
    if args.command == "lm-train":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch environment")
        tokenizer = ByteBPE.load(args.tokenizer)
        lm_config = model_config_for_profile(
            tokenizer.vocab_size,
            args.profile,
            width=args.width,
            heads=args.heads,
            layers=args.layers,
            context_length=args.context_length,
            feedforward_width=args.feedforward_width,
            dropout=args.dropout,
        )
        seed_everything(args.seed)
        model = GenesisLM(lm_config)
        result = train_lm(
            model,
            load_tokenized_split(args.dataset, tokenizer, args.cache_dir, "train"),
            load_tokenized_split(args.dataset, tokenizer, args.cache_dir, "validation"),
            args.steps,
            args.batch_size,
            args.learning_rate,
            args.seed,
            torch.device(args.device),
            args.checkpoint,
            args.log,
            args.resume,
            {
                "dataset_sha256": hashlib.sha256(
                    (args.dataset / "manifest.json").read_bytes()
                ).hexdigest(),
                "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
                "profile": args.profile,
                "learning_rate": args.learning_rate,
            },
        )
        training_record = {
            **result,
            "parameters": parameter_count(model),
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
            "cuda_version": torch.version.cuda if args.device == "cuda" else None,
            "seed": args.seed,
            "profile": args.profile,
            "learning_rate": args.learning_rate,
            "batch_size": args.batch_size,
            "model_config": {
                "vocab_size": lm_config.vocab_size,
                "width": lm_config.width,
                "heads": lm_config.heads,
                "layers": lm_config.layers,
                "context_length": lm_config.context_length,
                "feedforward_width": lm_config.feedforward_width,
                "dropout": lm_config.dropout,
            },
            "checkpoint": str(args.checkpoint),
            "training_log": str(args.log),
            "dataset_sha256": hashlib.sha256(
                (args.dataset / "manifest.json").read_bytes()
            ).hexdigest(),
            "tokenizer_sha256": hashlib.sha256(args.tokenizer.read_bytes()).hexdigest(),
            "torch_version": str(torch.__version__),
            "python_version": sys.version,
            "platform": platform.platform(),
        }
        args.result.parent.mkdir(parents=True, exist_ok=True)
        args.result.write_text(json.dumps(training_record, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({**training_record, "checkpoint": str(args.checkpoint)}, indent=2))
        return
    if args.command == "lm-generate":
        tokenizer = ByteBPE.load(args.tokenizer)
        model, _, metadata = load_lm_checkpoint(args.checkpoint, torch.device("cpu"))
        _validate_checkpoint_tokenizer(args.tokenizer, tokenizer, metadata)
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model checkpoint")
        prompt = torch.tensor([tokenizer.encode(args.prompt)], dtype=torch.long)
        sampled = model.generate(
            prompt, args.tokens, args.temperature, args.top_k, torch.Generator().manual_seed(0)
        )
        print(tokenizer.decode(sampled[0].tolist()))
        return
    if args.command == "lm-evaluate":
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable in this PyTorch environment")
        device = torch.device(args.device)
        tokenizer = ByteBPE.load(args.tokenizer)
        test_docs = [
            json.loads(line)
            for line in (args.dataset / "test.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        train_sequence = load_tokenized_split(args.dataset, tokenizer, args.cache_dir, "train")
        sequence = torch.tensor(
            load_tokenized_split(args.dataset, tokenizer, args.cache_dir, "test"),
            dtype=torch.long,
            device=device,
        )
        trained, _, metadata = load_lm_checkpoint(args.checkpoint, device)
        _validate_checkpoint_tokenizer(args.tokenizer, tokenizer, metadata)
        if tokenizer.vocab_size != trained.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model checkpoint")
        seed_everything(int(metadata["seed"]))
        random_model = GenesisLM(trained.config).to(device)
        trained.eval()
        random_model.eval()
        with torch.inference_mode():

            def measure(model: GenesisLM) -> float:
                total_loss = 0.0
                count = 0
                for start in range(0, sequence.numel() - 1, model.config.context_length):
                    tokens = sequence[start : start + model.config.context_length + 1]
                    if tokens.numel() < 2:
                        continue
                    logits = model(tokens[:-1].unsqueeze(0))
                    total_loss += float(
                        torch.nn.functional.cross_entropy(
                            logits.reshape(-1, model.config.vocab_size),
                            tokens[1:].reshape(-1),
                            reduction="sum",
                        )
                    )
                    count += tokens.numel() - 1
                return total_loss / count

            random_loss, trained_loss = measure(random_model), measure(trained)
            frequencies = (
                torch.bincount(
                    torch.tensor(train_sequence, dtype=torch.long), minlength=tokenizer.vocab_size
                ).to(torch.float64)
                + 1.0
            )
            unigram_loss = float(
                -torch.log((frequencies / frequencies.sum())[sequence[1:].cpu()]).mean()
            )
        prompt = torch.tensor([tokenizer.encode("A triangle has")], dtype=torch.long, device=device)
        random_sample = random_model.generate(
            prompt, 16, 0.8, 20, torch.Generator(device=device).manual_seed(21)
        )
        trained_sample = trained.generate(
            prompt, 16, 0.8, 20, torch.Generator(device=device).manual_seed(21)
        )
        knowledge_path = args.dataset / "knowledge-test.jsonl"
        knowledge_cases = [
            json.loads(line)
            for line in knowledge_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        test_document_ids = {doc["document_id"] for doc in test_docs}
        if not knowledge_cases:
            raise ValueError("the experimental knowledge corpus is empty")
        if any(case["source_document_id"] not in test_document_ids for case in knowledge_cases):
            raise ValueError("knowledge probes must reference documents in the held-out test split")
        fact_probes = [
            (
                case["probe_id"],
                case["source_document_id"],
                case["category"],
                formulation,
                question,
                case["expected_term"],
            )
            for case in knowledge_cases
            for formulation, question in (
                ("direct", case["direct_question"]),
                ("rephrased", case["rephrased_question"]),
            )
        ]
        fact_results: list[dict[str, object]] = []
        fact_generation_seconds: list[float] = []
        for probe_id, document_id, category, formulation, fact_question, expected in fact_probes:
            probe = torch.tensor([tokenizer.encode(fact_question)], dtype=torch.long, device=device)
            generation_started = time.perf_counter()
            sample = trained.generate(
                probe, 28, 0.8, 20, torch.Generator(device=device).manual_seed(23)
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            fact_generation_seconds.append(time.perf_counter() - generation_started)
            answer = tokenizer.decode(sample[0, probe.shape[1] :].tolist())
            fact_results.append(
                {
                    "probe_id": probe_id,
                    "source_document_id": document_id,
                    "category": category,
                    "training_exposure": next(
                        case["training_exposure"]
                        for case in knowledge_cases
                        if case["probe_id"] == probe_id
                    ),
                    "exposure_document_ids": next(
                        case.get("exposure_document_ids", [])
                        for case in knowledge_cases
                        if case["probe_id"] == probe_id
                    ),
                    "exposure_notes": next(
                        case["exposure_notes"]
                        for case in knowledge_cases
                        if case["probe_id"] == probe_id
                    ),
                    "formulation": formulation,
                    "question": fact_question,
                    "expected_term": expected,
                    "generated_answer": answer,
                    "exact_term_present": expected in answer.casefold(),
                }
            )
        training_exposure_summary: dict[str, dict[str, float | int]] = {}
        for exposure in ("present_in_training", "not_found_in_training", "not_assessed"):
            for formulation in ("direct", "rephrased"):
                matching = [
                    item
                    for item in fact_results
                    if item["training_exposure"] == exposure and item["formulation"] == formulation
                ]
                if matching:
                    training_exposure_summary[f"{exposure}_{formulation}"] = {
                        "cases": len(matching),
                        "exact_term_accuracy": sum(
                            bool(item["exact_term_present"]) for item in matching
                        )
                        / len(matching),
                    }
        record = {
            "seed": metadata["seed"],
            "device": str(device),
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
            "cuda_version": torch.version.cuda if device.type == "cuda" else None,
            "python_version": metadata.get("python_version"),
            "torch_version": metadata.get("torch_version"),
            "numpy_version": np.__version__,
            "platform": metadata.get("platform"),
            "model_config": metadata.get("model_config"),
            "dataset_sha256": metadata.get("dataset_sha256"),
            "evaluation_dataset_sha256": hashlib.sha256(
                (args.dataset / "manifest.json").read_bytes()
            ).hexdigest(),
            "evaluation_dataset_id": json.loads(
                (args.dataset / "manifest.json").read_text(encoding="utf-8")
            ).get("dataset_id"),
            "evaluation_dataset_matches_training": metadata.get("dataset_sha256")
            == hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest(),
            "tokenizer_sha256": metadata.get("tokenizer_sha256"),
            "training_seconds": metadata.get("training_seconds"),
            "training_loss": metadata.get("training_loss"),
            "tokens_per_second": (
                int(metadata["tokens_processed"]) / float(metadata["training_seconds"])
                if metadata.get("training_seconds")
                else None
            ),
            "profile": metadata.get("profile"),
            "learning_rate": metadata.get("learning_rate"),
            "batch_size": metadata.get("batch_size"),
            "latest_invocation_training_seconds": metadata.get(
                "latest_invocation_training_seconds"
            ),
            "process_peak_working_set_bytes": metadata.get("process_peak_working_set_bytes"),
            "process_working_set_bytes": metadata.get("process_working_set_bytes"),
            "cuda_peak_allocated_bytes": metadata.get("cuda_peak_allocated_bytes"),
            "tokens_processed": metadata.get("tokens_processed"),
            "parameters": parameter_count(trained),
            "vocab_size": tokenizer.vocab_size,
            "test_documents": [doc["document_id"] for doc in test_docs],
            "knowledge_probe_ids": [case["probe_id"] for case in knowledge_cases],
            "test_tokens": sequence.numel(),
            "generation_config": {"temperature": 0.8, "top_k": 20, "fact_probe_tokens": 28},
            "random_test_loss": random_loss,
            "random_perplexity": float(np.exp(random_loss)),
            "trained_test_loss": trained_loss,
            "trained_perplexity": float(np.exp(trained_loss)),
            "unigram_test_loss": unigram_loss,
            "unigram_perplexity": float(np.exp(unigram_loss)),
            "test_loss_delta": trained_loss - random_loss,
            "prompt": "A triangle has",
            "random_output": tokenizer.decode(random_sample[0].tolist()),
            "trained_output": tokenizer.decode(trained_sample[0].tolist()),
            "heldout_fact_probes": fact_results,
            "training_exposure_summary": training_exposure_summary,
            "heldout_fact_exact_term_accuracy": sum(
                bool(item["exact_term_present"]) for item in fact_results
            )
            / len(fact_results),
            "direct_fact_exact_term_accuracy": sum(
                bool(item["exact_term_present"])
                for item in fact_results
                if item["formulation"] == "direct"
            )
            / len(knowledge_cases),
            "rephrased_fact_exact_term_accuracy": sum(
                bool(item["exact_term_present"])
                for item in fact_results
                if item["formulation"] == "rephrased"
            )
            / len(knowledge_cases),
            "generation_tokens_per_probe": 28,
            "mean_fact_probe_generation_latency_seconds": sum(fact_generation_seconds)
            / len(fact_generation_seconds),
            "cuda_available": torch.cuda.is_available(),
            "evaluation_cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(record, indent=2), encoding="utf-8")
        _write_e02_loss_plot(record, args.plot)
        print(json.dumps(record, indent=2))
        return
    if args.command == "lm-report":
        evaluation_record = json.loads(args.evaluation.read_text(encoding="utf-8"))
        training_rows = [
            json.loads(line)
            for line in args.training_log.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        memory_results = (
            json.loads(args.memory_results.read_text(encoding="utf-8"))
            if args.memory_results is not None
            else None
        )
        generate_lm_report(evaluation_record, training_rows, args.output, memory_results)
        print(f"Saved E02 research report to {args.output}")
        return
    if args.command == "individual":
        store = IndividualStore(args.database)
        if args.action == "create":
            if args.temperature <= 0 or args.top_k < 1 or args.tokens < 0:
                raise ValueError("generation settings must be positive (tokens may be zero)")
            print(
                store.create(
                    args.name or "",
                    "genesis-lm-v0.2",
                    {
                        "temperature": args.temperature,
                        "top_k": args.top_k,
                        "max_new_tokens": args.tokens,
                    },
                )
            )
        elif args.action == "list":
            print(json.dumps(store.list_individuals(), indent=2))
        elif args.action == "remember":
            print(store.remember(args.id or "", args.text or "", args.source))
        else:
            print(json.dumps(store.recall(args.id or "", args.text or ""), indent=2))
        return
    if args.command == "chat":
        store = IndividualStore(args.database)
        model, _, metadata = load_lm_checkpoint(args.checkpoint, torch.device("cpu"))
        tokenizer = ByteBPE.load(args.tokenizer)
        _validate_checkpoint_tokenizer(args.tokenizer, tokenizer, metadata)
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model checkpoint")
        print("Genesis experimental session. Enter /exit to stop.")
        while True:
            question = input("> ").strip()
            if question == "/exit":
                break
            memories = store.recall(args.id, question, limit=3)
            memory_context = "\n".join(item["text"] for item in memories)
            chat_prompt = f"Memory: {memory_context}\nQuestion: {question}\nAnswer:"
            prompt_tokens = tokenizer.encode(chat_prompt)[-model.config.context_length :]
            input_ids = torch.tensor([prompt_tokens], dtype=torch.long)
            generated = model.generate(input_ids, args.tokens, args.temperature, args.top_k)
            print(tokenizer.decode(generated[0, len(prompt_tokens) :].tolist()).strip())
        return
    if args.command == "e02-memory":
        store = IndividualStore(args.database)
        if store.list_individuals():
            raise ValueError("E02-Memory database must be empty; choose a new --database path")
        model, _, metadata = load_lm_checkpoint(args.checkpoint, torch.device("cpu"))
        tokenizer = ByteBPE.load(args.tokenizer)
        _validate_checkpoint_tokenizer(args.tokenizer, tokenizer, metadata)
        if tokenizer.vocab_size != model.config.vocab_size:
            raise ValueError("tokenizer vocabulary does not match model checkpoint")
        individuals = [
            ("Memory A", "amber-731", "controlled-world:A"),
            ("Memory B", "cobalt-284", "controlled-world:B"),
        ]
        results: list[dict[str, object]] = []
        for name, code, source in individuals:
            individual_id = store.create(
                name,
                str(metadata.get("model_version", "genesis-lm-v1")),
                {
                    "temperature": args.temperature,
                    "top_k": args.top_k,
                    "max_new_tokens": args.tokens,
                },
            )
            store.remember(individual_id, f"Experimental code is {code}.", source)
            # Compare the same question with no retrieved row and with only this owner's row.
            own_memories = store.recall(individual_id, "code", limit=3)
            for condition, memory_text in (
                ("without_memory", "none"),
                ("own_memory", " ".join(item["text"] for item in own_memories) or "none"),
            ):
                prompt_text = f"Memory: {memory_text}\nCode? Answer:"
                prompt_ids = tokenizer.encode(prompt_text)[-model.config.context_length :]
                actual_context = tokenizer.decode(prompt_ids)
                generated = model.generate(
                    torch.tensor([prompt_ids], dtype=torch.long),
                    args.tokens,
                    args.temperature,
                    args.top_k,
                    torch.Generator().manual_seed(args.seed),
                )
                answer = tokenizer.decode(generated[0, len(prompt_ids) :].tolist())
                results.append(
                    {
                        "individual_id": individual_id,
                        "condition": condition,
                        "expected_code": code,
                        "retrieved_memory_count": len(own_memories)
                        if condition == "own_memory"
                        else 0,
                        "expected_code_inserted_in_context": code in actual_context,
                        "generated_answer": answer,
                        "correct_code_generated": code in answer,
                    }
                )
        reopened = IndividualStore(args.database)
        results_record = {
            "seed": args.seed,
            "device": "cpu",
            "python_version": sys.version,
            "torch_version": str(torch.__version__),
            "platform": platform.platform(),
            "model_config": {
                "vocab_size": model.config.vocab_size,
                "width": model.config.width,
                "heads": model.config.heads,
                "layers": model.config.layers,
                "context_length": model.config.context_length,
                "feedforward_width": model.config.feedforward_width,
                "dropout": model.config.dropout,
            },
            "generation_config": {
                "temperature": args.temperature,
                "top_k": args.top_k,
                "max_new_tokens": args.tokens,
            },
            "checkpoint": str(args.checkpoint),
            "model_seed": metadata.get("seed"),
            "individual_count_after_reopen": len(reopened.list_individuals()),
            "conditions": results,
        }
        output = Path("results/e02-memory-evaluation.json")
        output.write_text(json.dumps(results_record, indent=2), encoding="utf-8")
        print(json.dumps(results_record, indent=2))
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
        checkpoint_run_dir = args.checkpoint_dir / run_id
        rows: list[GroupResult] = []
        for seed in config.seeds:
            logger.info("seed_started", extra={"fields": {"seed": seed, "device": str(device)}})
            rows.extend(run_seed(config, seed, device, checkpoint_run_dir / f"seed-{seed}.pt"))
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
        summaries = [{key: row.get(key) for key in summary_fields} for row in stored_rows]
        print(json.dumps(summaries, indent=2))
    else:
        generate_report(stored_rows, args.output)
        print(f"Wrote report to {args.output}")


if __name__ == "__main__":
    main()
