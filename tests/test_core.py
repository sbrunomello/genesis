import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from genesis.checkpoint import load_checkpoint, save_checkpoint
from genesis.cli import _write_e02_loss_plot
from genesis.cli import main as cli_main
from genesis.cognition import model_config_for_profile
from genesis.config import ExperimentConfig, load_config
from genesis.experiment import _mutual_information, resolve_device, run_seed, seed_everything
from genesis.neural import Receiver, Sender
from genesis.report import generate_lm_report, generate_report
from genesis.telemetry import persist, read_results
from genesis.world import one_hot, sample_stimuli


def test_e02_plot_is_vector_and_contains_measured_metric_values(tmp_path: Path) -> None:
    plot = tmp_path / "loss.svg"
    _write_e02_loss_plot(
        {"random_test_loss": 22.2, "trained_test_loss": 6.1, "unigram_test_loss": 4.5},
        plot,
    )

    svg = plot.read_text(encoding="utf-8")
    assert '<svg xmlns="http://www.w3.org/2000/svg"' in svg
    assert "22.200" in svg
    assert "6.100" in svg
    assert "4.500" in svg


def test_model_profiles_are_configurable_and_validated() -> None:
    smoke = model_config_for_profile(320, "smoke")
    development = model_config_for_profile(320, "development", width=48, heads=4)
    research = model_config_for_profile(320, "research")
    assert (smoke.width, smoke.layers, smoke.context_length) == (16, 1, 32)
    assert (development.width, development.heads, development.context_length) == (48, 4, 64)
    assert research.width == 256 and research.layers == 6
    with pytest.raises(ValueError, match="width divisible"):
        model_config_for_profile(320, "development", width=31)


def test_e02_report_contains_measured_curve_probes_and_memory(tmp_path: Path) -> None:
    report = tmp_path / "e02.html"
    generate_lm_report(
        {
            "device": "cpu",
            "gpu": None,
            "random_test_loss": 22.2,
            "trained_test_loss": 6.1,
            "unigram_test_loss": 4.5,
            "trained_output": "an observed bad output",
            "training_exposure_summary": {"present_in_training_direct": {"cases": 1}},
            "heldout_fact_probes": [
                {
                    "formulation": "rephrased",
                    "training_exposure": "present_in_training",
                    "exposure_document_ids": ["dialogue-02"],
                    "exposure_notes": "Observed in the training split.",
                    "question": "Rephrased question?",
                    "expected_term": "answer",
                    "generated_answer": "observed string",
                    "exact_term_present": False,
                }
            ],
        },
        [
            {"step": 1, "training_loss": 10.0, "validation_loss": 11.0},
            {"step": 2, "training_loss": 8.0, "validation_loss": 9.0},
        ],
        report,
        {"individual_count_after_reopen": 2, "conditions": []},
    )

    output = report.read_text(encoding="utf-8")
    assert "Observed learning curve" in output
    assert "Rephrased question?" in output
    assert "observed bad output" in output
    assert "dialogue-02" in output
    assert "Individuals after store reopen: 2" in output


def test_environment_reproducibility_and_observation_shape() -> None:
    first = sample_stimuli(32, 4, torch.Generator().manual_seed(7))
    second = sample_stimuli(32, 4, torch.Generator().manual_seed(7))
    assert torch.equal(first, second)
    observed = one_hot(torch.tensor([2]), 4)
    assert observed.tolist() == [[0.0, 0.0, 1.0, 0.0]]
    receiver_input = one_hot(torch.tensor([1]), 4)
    assert receiver_input.shape == (1, 4)


def test_sender_and_receiver_have_independent_parameters_and_update() -> None:
    sender, receiver = Sender(4, 4, 8), Receiver(4, 4, 8)
    assert not set(map(id, sender.parameters())) & set(map(id, receiver.parameters()))
    before = [p.detach().clone() for p in sender.parameters()]
    loss = sender(torch.eye(4)).sum() + receiver(torch.eye(4)).sum()
    loss.backward()
    torch.optim.SGD(sender.parameters(), lr=0.01).step()
    assert any(
        not torch.equal(old, new) for old, new in zip(before, sender.parameters(), strict=True)
    )


def test_evaluation_does_not_change_weights() -> None:
    sender, receiver = Sender(4, 4, 8), Receiver(4, 4, 8)
    originals = [copy.deepcopy(m.state_dict()) for m in (sender, receiver)]
    sender.eval()
    receiver.eval()
    with torch.inference_mode():
        sender(torch.eye(4))
        receiver(torch.eye(4))
    for model, original in zip((sender, receiver), originals, strict=True):
        assert all(torch.equal(value, original[key]) for key, value in model.state_dict().items())


def test_checkpoint_round_trip(tmp_path) -> None:
    sender, receiver = Sender(4, 4, 8), Receiver(4, 4, 8)
    path = tmp_path / "pair.pt"
    metadata = {"stimuli": 4, "symbols": 4, "hidden_size": 8, "seed": 2}
    save_checkpoint(path, sender, receiver, metadata)
    loaded_sender, loaded_receiver, loaded_metadata = load_checkpoint(path, torch.device("cpu"))
    assert loaded_metadata == metadata
    assert all(
        torch.equal(a, b)
        for a, b in zip(sender.parameters(), loaded_sender.parameters(), strict=True)
    )
    assert all(
        torch.equal(a, b)
        for a, b in zip(receiver.parameters(), loaded_receiver.parameters(), strict=True)
    )


def test_checkpoint_save_refuses_to_replace_an_existing_run(tmp_path) -> None:
    sender = Sender(4, 4, 8)
    receiver = Receiver(4, 4, 8)
    path = tmp_path / "run.pt"
    save_checkpoint(path, sender, receiver, {"stimuli": 4, "symbols": 4, "hidden_size": 8})
    previous = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_checkpoint(path, sender, receiver, {"stimuli": 4, "symbols": 4, "hidden_size": 8})
    assert path.read_bytes() == previous


def test_e01_cli_checkpoints_are_grouped_by_unique_run_id(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "genesis",
            "run",
            "--episodes",
            "8",
            "--seeds",
            "5",
            "6",
            "--output",
            str(tmp_path / "e01.sqlite3"),
            "--checkpoint-dir",
            str(tmp_path / "checkpoints"),
        ],
    )
    cli_main()

    run_directories = list((tmp_path / "checkpoints").glob("e01-*"))
    assert len(run_directories) == 1
    assert {path.name for path in run_directories[0].glob("*.pt")} == {"seed-5.pt", "seed-6.pt"}


def test_mutual_information_bounds() -> None:
    identity = np.eye(4, dtype=np.int64) * 25
    assert _mutual_information(identity) == pytest.approx(2.0)
    assert _mutual_information(np.ones((4, 4), dtype=np.int64)) == pytest.approx(0.0)


def test_reduced_experiment_and_controls(tmp_path) -> None:
    config = ExperimentConfig(
        episodes=64, seeds=(5,), eval_episodes=64, eval_interval=32, hidden_size=8
    )
    seed_everything(5)
    initial_sender, initial_receiver = Sender(4, 4, 8), Receiver(4, 4, 8)
    checkpoint = tmp_path / "trained.pt"
    results = run_seed(config, 5, resolve_device("cpu"), checkpoint)
    assert {row.group for row in results} == {
        "no_communication",
        "random_communication",
        "learned_communication",
        "predefined_protocol",
    }
    assert next(row for row in results if row.group == "predefined_protocol").accuracy == 1.0
    assert (
        next(row for row in results if row.group == "learned_communication").causal_accuracy
        is not None
    )
    assert all(len(row.episode_trace) == config.eval_episodes for row in results)
    trained_sender, trained_receiver, _ = load_checkpoint(checkpoint, torch.device("cpu"))
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            initial_sender.parameters(), trained_sender.parameters(), strict=True
        )
    )
    assert any(
        not torch.equal(before, after)
        for before, after in zip(
            initial_receiver.parameters(), trained_receiver.parameters(), strict=True
        )
    )


def test_config_validation() -> None:
    with pytest.raises(ValueError):
        ExperimentConfig(episodes=0)


def test_versioned_json_config() -> None:
    root = Path(__file__).resolve().parents[1]
    config = load_config(root / "configs" / "e01-quick.json")
    assert config.episodes == 2_000
    assert config.seeds == (11, 23, 37)


def test_cli_help() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "genesis.cli", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "evaluate" in result.stdout
    assert "lm-train" in result.stdout
    assert "individual" in result.stdout


@pytest.mark.integration
def test_persistence_and_html_report(tmp_path) -> None:
    config = ExperimentConfig(
        episodes=4, seeds=(9,), eval_episodes=32, eval_interval=2, hidden_size=4
    )
    results = run_seed(config, 9, resolve_device("cpu"))
    database = tmp_path / "runs.sqlite3"
    persist(results, {"run_id": "test-run", **config.to_dict()}, database)
    loaded = read_results(database, "test-run")
    assert len(loaded) == 4
    assert all(len(row["episode_trace"]) == 32 for row in loaded)
    report = tmp_path / "report.html"
    generate_report(loaded, report)
    content = report.read_text(encoding="utf-8")
    assert "E01" in content
    assert "95% t interval" in content
    assert "Episode inspection" in content
