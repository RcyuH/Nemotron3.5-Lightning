from __future__ import annotations

import json
import os
import sqlite3
import tempfile
import zlib
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..models import SourceRecord
from ..utils import atomic_write_json
from .normalize import normalize_row
from .reader import discover_metadata_files, infer_dataset_name, iter_metadata_rows


SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
  record_id TEXT PRIMARY KEY,
  task_key TEXT NOT NULL,
  repo_key TEXT NOT NULL,
  repo TEXT NOT NULL,
  pull_number INTEGER,
  base_commit TEXT NOT NULL,
  patch_hash TEXT NOT NULL,
  source_dataset TEXT NOT NULL,
  source_revision TEXT NOT NULL,
  priority INTEGER NOT NULL,
  payload BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_records_repo ON records(repo_key, task_key, priority);
CREATE INDEX IF NOT EXISTS idx_records_task_choice ON records(task_key, priority, record_id);
CREATE TABLE IF NOT EXISTS task_status (
  task_key TEXT PRIMARY KEY,
  conflict INTEGER NOT NULL DEFAULT 0,
  variants INTEGER NOT NULL DEFAULT 1
);
"""


def _priority(dataset: str) -> int:
    return (
        0
        if dataset == "SWE-rebench-V2"
        else 1
        if dataset == "SWE-rebench-V2-PRs"
        else 2
    )


def build_index(
    metadata_paths: list[Path],
    revisions: dict[str, str],
    database_path: Path,
) -> dict[str, Any]:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{database_path.name}.", suffix=".building", dir=database_path.parent
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    connection: sqlite3.Connection | None = sqlite3.connect(temporary_path)
    connection.executescript(SCHEMA)
    accepted = rejected = 0
    files = discover_metadata_files(metadata_paths)
    try:
        for path in files:
            dataset = infer_dataset_name(path)
            revision = revisions.get(dataset, "UNPINNED")
            for row_index, row in iter_metadata_rows(path):
                try:
                    record = normalize_row(
                        row,
                        source_dataset=dataset,
                        source_revision=revision,
                        source_path=path,
                        row_index=row_index,
                    )
                except (TypeError, ValueError):
                    rejected += 1
                    continue
                payload = zlib.compress(
                    json.dumps(
                        asdict(record), ensure_ascii=False, sort_keys=True
                    ).encode("utf-8"),
                    level=3,
                )
                cursor = connection.execute(
                    """INSERT OR IGNORE INTO records
                    (record_id, task_key, repo_key, repo, pull_number, base_commit, patch_hash,
                     source_dataset, source_revision, priority, payload)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        record.record_id,
                        record.task_key,
                        record.repo_key,
                        record.repo,
                        record.pull_number,
                        record.base_commit,
                        record.patch_hash,
                        record.source_dataset,
                        record.source_revision,
                        _priority(record.source_dataset),
                        payload,
                    ),
                )
                accepted += cursor.rowcount
                if accepted % 1000 == 0:
                    connection.commit()
        connection.execute("DELETE FROM task_status")
        connection.execute(
            """INSERT INTO task_status(task_key, conflict, variants)
            SELECT task_key,
                   CASE WHEN COUNT(DISTINCT base_commit || ':' || patch_hash) > 1 THEN 1 ELSE 0 END,
                   COUNT(*)
            FROM records GROUP BY task_key"""
        )
        connection.commit()
        stats = {
            "database": str(database_path),
            "files": [str(path) for path in files],
            "accepted_records": accepted,
            "rejected_records": rejected,
            "repositories": connection.execute(
                "SELECT COUNT(DISTINCT repo_key) FROM records"
            ).fetchone()[0],
            "tasks": connection.execute("SELECT COUNT(*) FROM task_status").fetchone()[
                0
            ],
            "conflicts": connection.execute(
                "SELECT COUNT(*) FROM task_status WHERE conflict=1"
            ).fetchone()[0],
        }
        connection.close()
        connection = None
        os.replace(temporary_path, database_path)
        atomic_write_json(database_path.with_suffix(".summary.json"), stats)
        return stats
    finally:
        if connection is not None:
            connection.close()
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass


def ensure_query_indexes(path: Path) -> None:
    """Add the covering lookup index to an existing database without rebuilding it."""
    if not path.is_file():
        raise FileNotFoundError(path)
    connection = sqlite3.connect(path, timeout=60)
    try:
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_records_task_choice "
            "ON records(task_key, priority, record_id)"
        )
        connection.commit()
    finally:
        connection.close()


class MetadataIndex:
    def __init__(self, path: Path):
        self.path = path

    def repositories(self, *, include_conflicts: bool = False) -> list[str]:
        connection = sqlite3.connect(self.path)
        try:
            condition = "" if include_conflicts else "WHERE ts.conflict=0"
            rows = connection.execute(
                f"""SELECT DISTINCT r.repo_key FROM records r
                JOIN task_status ts ON ts.task_key=r.task_key {condition}
                ORDER BY r.repo_key"""
            )
            return [row[0] for row in rows]
        finally:
            connection.close()

    @staticmethod
    def _selection_query(columns: str, limit: int | None) -> str:
        query = f"""SELECT {columns} FROM records r
        JOIN task_status ts ON ts.task_key=r.task_key
        WHERE r.repo_key=? AND ts.conflict=0
          AND r.record_id=(SELECT r2.record_id FROM records r2 WHERE r2.task_key=r.task_key
                           ORDER BY r2.priority, r2.record_id LIMIT 1)
        ORDER BY r.task_key"""
        if limit is not None:
            query += " LIMIT ?"
        return query

    def record_identities_for_repo(
        self, key: str, limit: int | None = None
    ) -> list[tuple[str, str]]:
        connection = sqlite3.connect(self.path)
        try:
            return connection.execute(
                self._selection_query("r.repo, r.record_id", limit),
                [key] if limit is None else [key, limit],
            ).fetchall()
        finally:
            connection.close()

    def records_for_repo(
        self, key: str, limit: int | None = None
    ) -> Iterator[SourceRecord]:
        connection = sqlite3.connect(self.path)
        query = self._selection_query("r.payload", limit)
        parameters = [key] if limit is None else [key, limit]
        try:
            for (payload,) in connection.execute(query, parameters):
                yield SourceRecord(**json.loads(zlib.decompress(payload)))
        finally:
            connection.close()
