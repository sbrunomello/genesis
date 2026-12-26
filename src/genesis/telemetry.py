"""SQLite persistence for experiment configuration and aggregate observations."""

import json
import sqlite3
from pathlib import Path

from genesis.experiment import GroupResult


def persist(results: list[GroupResult], config: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute(
            """CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                config_json TEXT NOT NULL,
                created_utc TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )"""
        )
        connection.execute(
            """CREATE TABLE IF NOT EXISTS group_results (
            run_id TEXT NOT NULL, group_name TEXT NOT NULL, seed INTEGER NOT NULL,
            result_json TEXT NOT NULL, PRIMARY KEY (run_id, group_name, seed),
            FOREIGN KEY (run_id) REFERENCES runs(run_id)
            )"""
        )
        run_id = str(config.get("run_id", "e01"))
        connection.execute(
            "INSERT OR REPLACE INTO runs(run_id, config_json) VALUES (?, ?)",
            (run_id, json.dumps(config, sort_keys=True)),
        )
        insert_results = (
            "INSERT OR REPLACE INTO group_results"
            "(run_id, group_name, seed, result_json) VALUES (?, ?, ?, ?)"
        )
        connection.executemany(
            insert_results,
            [
                (run_id, item.group, item.seed, json.dumps(item.to_dict(), sort_keys=True))
                for item in results
            ],
        )


def read_results(path: Path, run_id: str | None = None) -> list[dict[str, object]]:
    if not path.exists():
        raise FileNotFoundError(f"No experiment database found at {path}")
    with sqlite3.connect(path) as connection:
        if run_id is None:
            row = connection.execute(
                "SELECT run_id FROM runs ORDER BY created_utc DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if row is None:
                return []
            run_id = str(row[0])
        rows = connection.execute(
            "SELECT result_json FROM group_results WHERE run_id = ? ORDER BY group_name, seed",
            (run_id,),
        ).fetchall()
    return [json.loads(row[0]) for row in rows]
