"""Persistent cognitive identities with private, source-attributed textual memories."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path


class IndividualStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "CREATE TABLE IF NOT EXISTS individuals ("
                "id TEXT PRIMARY KEY, name TEXT NOT NULL, created_utc TEXT NOT NULL, "
                "model_version TEXT NOT NULL, state_json TEXT NOT NULL, "
                "generation_json TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS memories ("
                "id TEXT PRIMARY KEY, individual_id TEXT NOT NULL REFERENCES individuals(id), "
                "text TEXT NOT NULL, source TEXT NOT NULL, created_utc TEXT NOT NULL)"
            )
            db.execute(
                "CREATE INDEX IF NOT EXISTS memories_owner_idx "
                "ON memories(individual_id, created_utc)"
            )

    def create(
        self, name: str, model_version: str, generation: dict[str, object] | None = None
    ) -> str:
        if not name.strip() or not model_version.strip():
            raise ValueError("name and model version are required")
        identifier = str(uuid.uuid4())
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT INTO individuals VALUES (?, ?, ?, ?, ?, ?)",
                (
                    identifier,
                    name.strip(),
                    datetime.now(UTC).isoformat(),
                    model_version,
                    "{}",
                    json.dumps(generation or {}, sort_keys=True),
                ),
            )
        return identifier

    def list_individuals(self) -> list[dict[str, object]]:
        with sqlite3.connect(self.path) as db:
            db.row_factory = sqlite3.Row
            return [
                dict(row)
                for row in db.execute("SELECT * FROM individuals ORDER BY created_utc, id")
            ]

    def remember(self, individual_id: str, text: str, source: str) -> str:
        if not text.strip() or not source.strip():
            raise ValueError("memory text and source are required")
        identifier = str(uuid.uuid4())
        with sqlite3.connect(self.path) as db:
            exists = db.execute("SELECT 1 FROM individuals WHERE id=?", (individual_id,)).fetchone()
            if exists is None:
                raise KeyError(f"unknown individual: {individual_id}")
            db.execute(
                "INSERT INTO memories VALUES (?, ?, ?, ?, ?)",
                (
                    identifier,
                    individual_id,
                    text.strip(),
                    source.strip(),
                    datetime.now(UTC).isoformat(),
                ),
            )
        return identifier

    def recall(self, individual_id: str, query: str = "", limit: int = 5) -> list[dict[str, str]]:
        if limit < 1:
            raise ValueError("limit must be positive")
        terms = {part.casefold() for part in query.split() if part}
        with sqlite3.connect(self.path) as db:
            exists = db.execute("SELECT 1 FROM individuals WHERE id=?", (individual_id,)).fetchone()
            if exists is None:
                raise KeyError(f"unknown individual: {individual_id}")
            db.row_factory = sqlite3.Row
            rows = [
                dict(row)
                for row in db.execute(
                    "SELECT text, source, created_utc FROM memories WHERE individual_id=? "
                    "ORDER BY created_utc DESC, id DESC",
                    (individual_id,),
                )
            ]
        rows.sort(
            key=lambda row: (
                -sum(term in row["text"].casefold() for term in terms),
                row["created_utc"],
            ),
            reverse=False,
        )
        if terms:
            rows = [row for row in rows if any(term in row["text"].casefold() for term in terms)]
        return rows[:limit]
