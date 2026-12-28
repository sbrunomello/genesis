import copy
import json
import subprocess
import sys

import pytest
import torch

from genesis.cognition import (
    GenesisLM,
    ModelConfig,
    load_lm_checkpoint,
    parameter_count,
    save_lm_checkpoint,
    train_lm,
)
from genesis.individual import IndividualStore
from genesis.knowledge import (
    Document,
    load_documents_jsonl,
    load_knowledge_probes_jsonl,
    normalize_documents,
    split_documents,
    write_dataset,
)
from genesis.tokenizer import ByteBPE, cache_tokenized_splits, load_tokenized_split


@pytest.mark.integration
def test_goal02_cli_builds_trains_and_generates(tmp_path) -> None:
    dataset = tmp_path / "dataset"
    tokenizer = tmp_path / "tokenizer.json"
    cache = tmp_path / "cache"
    checkpoint = tmp_path / "genesis-lm.pt"
    training_log = tmp_path / "training.jsonl"
    training_result = tmp_path / "training-metrics.json"
    evaluation_json = tmp_path / "evaluation.json"
    evaluation_plot = tmp_path / "evaluation.svg"
    report = tmp_path / "e02-report.html"
    commands = [
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "lm-inspect",
            "--profile",
            "research",
            "--vocab-size",
            "260",
            "--device",
            "cpu",
            "--batch-size",
            "2",
        ],
        [sys.executable, "-m", "genesis.cli", "prepare-data", "--output", str(dataset)],
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "train-tokenizer",
            "--dataset",
            str(dataset),
            "--output",
            str(tokenizer),
            "--cache-dir",
            str(cache),
            "--vocab-size",
            "260",
        ],
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "lm-train",
            "--dataset",
            str(dataset),
            "--tokenizer",
            str(tokenizer),
            "--cache-dir",
            str(cache),
            "--checkpoint",
            str(checkpoint),
            "--log",
            str(training_log),
            "--result",
            str(training_result),
            "--steps",
            "1",
            "--batch-size",
            "2",
            "--seed",
            "11",
        ],
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "lm-evaluate",
            str(checkpoint),
            "--dataset",
            str(dataset),
            "--tokenizer",
            str(tokenizer),
            "--cache-dir",
            str(cache),
            "--output",
            str(evaluation_json),
            "--plot",
            str(evaluation_plot),
        ],
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "lm-report",
            "--evaluation",
            str(evaluation_json),
            "--training-log",
            str(training_log),
            "--output",
            str(report),
        ],
        [
            sys.executable,
            "-m",
            "genesis.cli",
            "lm-generate",
            str(checkpoint),
            "--tokenizer",
            str(tokenizer),
            "--prompt",
            "A",
            "--tokens",
            "2",
        ],
    ]
    results = [
        subprocess.run(command, check=True, capture_output=True, text=True) for command in commands
    ]
    assert checkpoint.exists()
    summary = json.loads(training_result.read_text(encoding="utf-8"))
    assert summary["tokens_processed"] == 128
    assert summary["tokens_per_second"] > 0
    assert summary["profile"] == "development"
    assert summary["device"] == "cpu" and summary["gpu"] is None
    assert summary["model_config"]["context_length"] == 64
    assert json.loads(results[0].stdout)["parameters"] == 5_265_152
    assert evaluation_json.exists() and evaluation_plot.exists() and report.exists()
    assert "E02 · Foundational Language and Knowledge Acquisition" in report.read_text(
        encoding="utf-8"
    )
    assert results[-1].stdout.startswith("A")
    knowledge_path = dataset / "knowledge-test.jsonl"
    knowledge_cases = load_knowledge_probes_jsonl(knowledge_path)
    manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
    train_text = (dataset / "train.jsonl").read_text(encoding="utf-8")
    heldout_ids = set(manifest["splits"]["test"])
    assert len(knowledge_cases) == 3
    assert all(probe.source_document_id in heldout_ids for probe in knowledge_cases)
    assert all(probe.direct_question not in train_text for probe in knowledge_cases)
    moon_probe = next(probe for probe in knowledge_cases if probe.probe_id == "moon-reflection")
    assert moon_probe.training_exposure == "present_in_training"
    assert moon_probe.exposure_document_ids == ("dialogue-02",)
    assert all(
        probe.training_exposure == "not_found_in_training"
        for probe in knowledge_cases
        if probe.probe_id != "moon-reflection"
    )


def test_bpe_round_trip_unicode_and_persistence(tmp_path) -> None:
    tokenizer = ByteBPE()
    tokenizer.train(["hello hello", "hello world", "naïve 🌱"], 280)
    text = "naïve 🌱 and hello"
    assert tokenizer.decode(tokenizer.encode(text)) == text
    special_ids = tokenizer.encode(text, add_bos=True, add_eos=True)
    assert special_ids[0] == tokenizer.special_token_ids["<bos>"]
    assert special_ids[-1] == tokenizer.special_token_ids["<eos>"]
    assert tokenizer.decode(special_ids, skip_special_tokens=False) == f"<bos>{text}<eos>"
    path = tmp_path / "vocab.json"
    tokenizer.save(path)
    assert ByteBPE.load(path).encode(text) == tokenizer.encode(text)


def test_dataset_deduplicates_and_splits_by_document() -> None:
    docs = [
        Document("a", "x", " same text "),
        Document("b", "x", "SAME TEXT"),
        Document("c", "y", "other"),
        Document("d", "z", "third"),
    ]
    assert len(normalize_documents(docs)) == 3
    first = split_documents(docs, seed=5)
    second = split_documents(docs, seed=5)
    assert first == second
    assert not (
        {item.document_id for item in first["train"]}
        & {item.document_id for item in first["validation"]}
    )
    assert not (
        {item.document_id for item in first["test"]}
        & (
            {item.document_id for item in first["train"]}
            | {item.document_id for item in first["validation"]}
        )
    )


def test_tokenized_split_cache_is_reproducible_and_fingerprinted(tmp_path) -> None:
    documents = [Document(f"d-{index}", "test", f"Document number {index}.") for index in range(8)]
    dataset_path = tmp_path / "dataset"
    cache_path = tmp_path / "cache"
    write_dataset(dataset_path, documents, seed=3)
    train_documents = [
        json.loads(line)
        for line in (dataset_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tokenizer = ByteBPE()
    tokenizer.train([item["text"] for item in train_documents], 270)
    counts = cache_tokenized_splits(dataset_path, tokenizer, cache_path)
    assert set(counts) == {"train", "validation", "test"}
    assert load_tokenized_split(dataset_path, tokenizer, cache_path, "train")
    with (dataset_path / "manifest.json").open("a", encoding="utf-8") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="token cache"):
        load_tokenized_split(dataset_path, tokenizer, cache_path, "train")


def test_jsonl_import_requires_and_preserves_provenance(tmp_path) -> None:
    path = tmp_path / "source.jsonl"
    record = {
        "document_id": "public-1",
        "category": "science",
        "text": "A measured fact.",
        "source": "Authorized source",
        "source_url": "https://example.invalid/source",
        "license": "CC-BY-4.0",
        "version": "2026-01",
        "obtained_utc": "2026-01-02T00:00:00Z",
        "redistribution": "Redistribution permitted with attribution",
    }
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    imported = load_documents_jsonl(path)[0]
    assert imported.source_url == record["source_url"]
    assert imported.license == record["license"]
    assert imported.obtained_utc == record["obtained_utc"]
    record.pop("license")
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid provenance"):
        load_documents_jsonl(path)


def test_model_shapes_causal_mask_and_parameter_update() -> None:
    torch.manual_seed(4)
    model = GenesisLM(
        ModelConfig(
            32, width=16, heads=4, layers=1, context_length=8, feedforward_width=32, dropout=0.0
        )
    )
    values = torch.randint(0, 32, (2, 6))
    logits = model(values)
    assert logits.shape == (2, 6, 32)
    changed_future = values.clone()
    changed_future[:, 5] = (changed_future[:, 5] + 1) % 32
    with torch.inference_mode():
        assert torch.equal(model(values)[:, :5], model(changed_future)[:, :5])
    before = copy.deepcopy(model.state_dict())
    loss = torch.nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, 32), values[:, 1:].reshape(-1)
    )
    loss.backward()
    torch.optim.AdamW(model.parameters(), lr=0.01).step()
    assert any(not torch.equal(before[key], value) for key, value in model.state_dict().items())
    assert parameter_count(model) > 0


def test_model_reduces_loss_on_a_fixed_synthetic_sequence() -> None:
    torch.manual_seed(81)
    model = GenesisLM(
        ModelConfig(
            8, width=8, heads=2, layers=1, context_length=3, feedforward_width=16, dropout=0.0
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    inputs = torch.tensor([[0, 1, 0]] * 8)
    targets = torch.tensor([[1, 0, 1]] * 8)
    with torch.inference_mode():
        initial_loss = torch.nn.functional.cross_entropy(
            model(inputs).reshape(-1, 8), targets.reshape(-1)
        )
    for _ in range(20):
        loss = torch.nn.functional.cross_entropy(model(inputs).reshape(-1, 8), targets.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        final_loss = torch.nn.functional.cross_entropy(
            model(inputs).reshape(-1, 8), targets.reshape(-1)
        )
    assert final_loss < initial_loss


def test_lm_checkpoint_round_trip_and_generation(tmp_path) -> None:
    model = GenesisLM(ModelConfig(260, 16, 4, 1, 8, 32, 0.0))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "lm.pt"
    save_lm_checkpoint(path, model, optimizer, 3, {"seed": 2})
    loaded, step, metadata = load_lm_checkpoint(path, torch.device("cpu"))
    assert step == 3 and metadata == {"seed": 2}
    assert torch.equal(model(torch.tensor([[1, 2]])), loaded(torch.tensor([[1, 2]])))
    before_generation = copy.deepcopy(loaded.state_dict())
    generated = loaded.generate(
        torch.tensor([[1, 2]]), 2, generator=torch.Generator().manual_seed(9)
    )
    assert generated.shape == (1, 4)
    assert all(
        torch.equal(before_generation[key], value) for key, value in loaded.state_dict().items()
    )


def test_individual_memory_is_persistent_and_isolated(tmp_path) -> None:
    path = tmp_path / "agents.sqlite3"
    store = IndividualStore(path)
    first, second = store.create("A", "v1"), store.create("B", "v1")
    store.remember(first, "A observed blue stone", "controlled-world:1")
    store.remember(second, "B observed green leaf", "controlled-world:2")
    reopened = IndividualStore(path)
    assert "blue stone" in reopened.recall(first, "blue")[0]["text"]
    assert reopened.recall(second, "blue") == []
    assert len(reopened.list_individuals()) == 2


def test_memory_survives_a_new_process(tmp_path) -> None:
    path = tmp_path / "restart.sqlite3"
    store = IndividualStore(path)
    individual_id = store.create("Restart test", "v1")
    store.remember(individual_id, "The code is amber-731", "test-fixture")
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json,sys; from pathlib import Path; from genesis.individual import "
            "IndividualStore; print(json.dumps(IndividualStore(Path(sys.argv[1])).recall("
            "sys.argv[2], 'amber'))) ",
            str(path),
            individual_id,
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "amber-731" in json.loads(result.stdout)[0]["text"]


def test_training_can_resume_from_optimizer_checkpoint(tmp_path) -> None:
    config = ModelConfig(16, 8, 2, 1, 8, 16, 0.0)
    torch.manual_seed(44)
    initial = GenesisLM(config)
    full_model = copy.deepcopy(initial)
    resumed_model = copy.deepcopy(initial)
    full_checkpoint = tmp_path / "full.pt"
    checkpoint = tmp_path / "resume.pt"
    logs = tmp_path / "training.jsonl"
    train_lm(
        full_model,
        list(range(16)) * 16,
        list(range(16)) * 12,
        3,
        2,
        0.001,
        8,
        torch.device("cpu"),
        full_checkpoint,
        tmp_path / "full.jsonl",
    )
    train_lm(
        resumed_model,
        list(range(16)) * 16,
        list(range(16)) * 12,
        2,
        2,
        0.001,
        8,
        torch.device("cpu"),
        checkpoint,
        logs,
    )
    train_lm(
        resumed_model,
        list(range(16)) * 16,
        list(range(16)) * 12,
        1,
        2,
        0.001,
        8,
        torch.device("cpu"),
        checkpoint,
        logs,
        resume=True,
    )
    _, step, metadata = load_lm_checkpoint(checkpoint, torch.device("cpu"))
    assert step == 3
    assert metadata["tokens_processed"] == 3 * 2 * config.context_length
    assert metadata["total_steps"] == 3
    assert len(logs.read_text(encoding="utf-8").splitlines()) == 3
    assert all(
        torch.equal(expected, actual)
        for expected, actual in zip(
            full_model.parameters(),
            load_lm_checkpoint(checkpoint, torch.device("cpu"))[0].parameters(),
            strict=True,
        )
    )


def test_training_resume_rejects_changed_dataset_fingerprint(tmp_path) -> None:
    config = ModelConfig(16, 8, 2, 1, 8, 16, 0.0)
    model = GenesisLM(config)
    checkpoint = tmp_path / "fingerprint.pt"
    train_lm(
        model,
        list(range(16)) * 16,
        list(range(16)) * 12,
        1,
        2,
        0.001,
        5,
        torch.device("cpu"),
        checkpoint,
        tmp_path / "fingerprint.jsonl",
        experiment_metadata={"dataset_sha256": "dataset-a", "tokenizer_sha256": "tokenizer-a"},
    )
    with pytest.raises(ValueError, match="dataset_sha256"):
        train_lm(
            model,
            list(range(16)) * 16,
            list(range(16)) * 12,
            1,
            2,
            0.001,
            5,
            torch.device("cpu"),
            checkpoint,
            tmp_path / "fingerprint.jsonl",
            resume=True,
            experiment_metadata={"dataset_sha256": "dataset-b", "tokenizer_sha256": "tokenizer-a"},
        )
