import copy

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
from genesis.knowledge import Document, normalize_documents, split_documents
from genesis.tokenizer import ByteBPE


def test_bpe_round_trip_unicode_and_persistence(tmp_path) -> None:
    tokenizer = ByteBPE()
    tokenizer.train(["hello hello", "hello world", "naïve 🌱"], 280)
    text = "naïve 🌱 and hello"
    assert tokenizer.decode(tokenizer.encode(text)) == text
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


def test_lm_checkpoint_round_trip_and_generation(tmp_path) -> None:
    model = GenesisLM(ModelConfig(260, 16, 4, 1, 8, 32, 0.0))
    optimizer = torch.optim.AdamW(model.parameters())
    path = tmp_path / "lm.pt"
    save_lm_checkpoint(path, model, optimizer, 3, {"seed": 2})
    loaded, step, metadata = load_lm_checkpoint(path, torch.device("cpu"))
    assert step == 3 and metadata == {"seed": 2}
    assert torch.equal(model(torch.tensor([[1, 2]])), loaded(torch.tensor([[1, 2]])))
    generated = loaded.generate(
        torch.tensor([[1, 2]]), 2, generator=torch.Generator().manual_seed(9)
    )
    assert generated.shape == (1, 4)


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


def test_training_can_resume_from_optimizer_checkpoint(tmp_path) -> None:
    config = ModelConfig(16, 8, 2, 1, 8, 16, 0.0)
    checkpoint = tmp_path / "resume.pt"
    logs = tmp_path / "training.jsonl"
    train_lm(
        GenesisLM(config),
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
        GenesisLM(config),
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
    _, step, _ = load_lm_checkpoint(checkpoint, torch.device("cpu"))
    assert step == 3
    assert len(logs.read_text(encoding="utf-8").splitlines()) == 3
