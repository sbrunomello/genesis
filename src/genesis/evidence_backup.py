"""Verified, no-overwrite copies of a generated evidence tree."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def backup_tree(source: Path, destination: Path) -> Path:
    """Copy a complete tree to a new destination and publish only after hash verification."""
    source_root = source.resolve(strict=True)
    if not source_root.is_dir():
        raise NotADirectoryError(source_root)
    destination_path = destination.absolute()
    if destination_path.exists():
        raise FileExistsError(f"refusing to overwrite evidence backup: {destination_path}")
    destination_resolved = destination_path.resolve()
    if (
        destination_resolved == source_root
        or destination_resolved.is_relative_to(source_root)
        or source_root.is_relative_to(destination_resolved)
    ):
        raise ValueError("source and backup destination must be separate directory trees")

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(f".{destination_path.name}.{uuid.uuid4().hex}.tmp")
    temporary.mkdir()
    files: list[dict[str, str | int]] = []
    try:
        for source_path in sorted(source_root.rglob("*")):
            relative = source_path.relative_to(source_root)
            target = temporary / relative
            if source_path.is_symlink():
                raise ValueError(f"evidence backup refuses symbolic links: {relative}")
            if source_path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not source_path.is_file():
                raise ValueError(f"unsupported evidence filesystem entry: {relative}")
            target.parent.mkdir(parents=True, exist_ok=True)
            before_hash = _sha256(source_path)
            shutil.copy2(source_path, target)
            target_hash = _sha256(target)
            after_hash = _sha256(source_path)
            if before_hash != target_hash or after_hash != target_hash:
                raise OSError(f"backup integrity verification failed: {relative}")
            files.append(
                {
                    "path": relative.as_posix(),
                    "size_bytes": target.stat().st_size,
                    "sha256": target_hash,
                }
            )
        manifest: dict[str, Any] = {
            "format_version": 1,
            "backup_id": (
                f"evidence-backup-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-"
                f"{uuid.uuid4().hex[:8]}"
            ),
            "source": str(source_root),
            "created_utc": datetime.now(UTC).isoformat(),
            "file_count": len(files),
            "artifacts": files,
        }
        (temporary / "backup-manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )
        os.rename(temporary, destination_path)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return destination_path


def verify_backup(destination: Path) -> int:
    """Verify every artifact listed in a completed external backup manifest."""
    manifest_path = destination / "backup-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("unsupported evidence backup manifest version")
    verified = 0
    for artifact in manifest["artifacts"]:
        path = destination / artifact["path"]
        if not path.is_file() or path.stat().st_size != artifact["size_bytes"]:
            raise ValueError(f"backup artifact is missing or has wrong size: {artifact['path']}")
        if _sha256(path) != artifact["sha256"]:
            raise ValueError(f"backup artifact hash mismatch: {artifact['path']}")
        verified += 1
    if verified != manifest["file_count"]:
        raise ValueError("backup file count does not match its manifest")
    return verified


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backup_parser = commands.add_parser("copy", help="copy and verify an evidence tree")
    backup_parser.add_argument("source", type=Path)
    backup_parser.add_argument("destination", type=Path)
    verify_parser = commands.add_parser("verify", help="verify a previously copied backup")
    verify_parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    if args.command == "copy":
        output = backup_tree(args.source, args.destination)
        count = verify_backup(output)
        print(f"Verified {count} evidence files in {output}")
    else:
        count = verify_backup(args.destination)
        print(f"Verified {count} evidence files in {args.destination}")


if __name__ == "__main__":
    main()
