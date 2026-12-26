from __future__ import annotations

import json

import pytest

from genesis.evidence_backup import backup_tree, verify_backup


def test_backup_copies_tree_and_verifies_every_hash(tmp_path) -> None:
    source = tmp_path / "evidence"
    source.mkdir()
    (source / "run.json").write_text('{"seed": 17}', encoding="utf-8")
    nested = source / "plot-inputs"
    nested.mkdir()
    (nested / "settings.json").write_text('{"dpi": 300}', encoding="utf-8")
    destination = tmp_path / "external-copy" / "goal-03"

    output = backup_tree(source, destination)

    assert output == destination
    assert verify_backup(destination) == 2
    manifest = json.loads((destination / "backup-manifest.json").read_text(encoding="utf-8"))
    assert manifest["file_count"] == 2
    assert (destination / "run.json").read_bytes() == (source / "run.json").read_bytes()
    assert (destination / "plot-inputs" / "settings.json").read_bytes() == (
        source / "plot-inputs" / "settings.json"
    ).read_bytes()


def test_backup_refuses_overwrite_overlap_and_detects_corruption(tmp_path) -> None:
    source = tmp_path / "evidence"
    source.mkdir()
    artifact = source / "result.json"
    artifact.write_text('{"result": 1}', encoding="utf-8")
    destination = tmp_path / "backup"
    backup_tree(source, destination)

    with pytest.raises(FileExistsError):
        backup_tree(source, destination)
    with pytest.raises(ValueError, match="separate"):
        backup_tree(source, source / "nested-backup")
    (destination / "result.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="wrong size|hash mismatch"):
        verify_backup(destination)
