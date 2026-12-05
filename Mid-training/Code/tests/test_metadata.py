from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import midtraining_data.metadata.index as index_module
from midtraining_data.metadata.audit import audit_metadata
from midtraining_data.metadata.index import (
    MetadataIndex,
    build_index,
    ensure_query_indexes,
)
from midtraining_data.metadata.normalize import normalize_row
from midtraining_data.metadata.reader import discover_metadata_files


def row(instance_id: str = "owner__repo-17") -> dict:
    return {
        "instance_id": instance_id,
        "repo": "Owner/Repo",
        "base_commit": "a" * 40,
        "patch": "diff --git a/a.py b/a.py\n",
        "test_patch": "",
        "problem_statement": "Fix it",
        "pr_description": "A fix",
        "created_at": "2026-01-01 00:00:00",
        "language": "python",
        "license": "MIT",
        "meta": {},
    }


def test_normalize_infers_pull_number(tmp_path: Path) -> None:
    record = normalize_row(
        row(),
        source_dataset="SWE-rebench-V2",
        source_revision="rev",
        source_path=tmp_path / "x.jsonl",
        row_index=0,
    )
    assert record.pull_number == 17
    assert record.repo_key == "owner/repo"
    assert record.task_key == "owner/repo#17"


def test_audit_and_index_deduplicate_source_priority(tmp_path: Path) -> None:
    v2 = tmp_path / "SWE-rebench-V2" / "data.jsonl"
    prs = tmp_path / "SWE-rebench-V2-PRs" / "data.jsonl"
    v2.parent.mkdir(parents=True)
    prs.parent.mkdir(parents=True)
    v2.write_text(json.dumps(row()) + "\n", encoding="utf-8")
    prs.write_text(json.dumps({**row(), "pull_number": 17}) + "\n", encoding="utf-8")
    revisions = {"SWE-rebench-V2": "rev-a", "SWE-rebench-V2-PRs": "rev-b"}
    audit = audit_metadata([tmp_path], revisions)
    assert audit["accepted_rows"] == 2
    assert audit["unique_tasks"] == 1

    database = tmp_path / "index.sqlite3"
    result = build_index([tmp_path], revisions, database)
    assert result["tasks"] == 1
    selected = list(MetadataIndex(database).records_for_repo("owner/repo"))
    assert len(selected) == 1
    assert selected[0].source_dataset == "SWE-rebench-V2"
    with sqlite3.connect(database) as connection:
        connection.execute("DROP INDEX idx_records_task_choice")
    ensure_query_indexes(database)
    ensure_query_indexes(database)  # Idempotent migration on resume.
    assert list(MetadataIndex(database).records_for_repo("owner/repo")) == selected
    with sqlite3.connect(database) as connection:
        plan = connection.execute(
            "EXPLAIN QUERY PLAN SELECT record_id FROM records WHERE task_key=? "
            "ORDER BY priority,record_id LIMIT 1",
            ("owner/repo#17",),
        ).fetchall()
    assert any("idx_records_task_choice" in str(step) for step in plan)


def test_discovery_ignores_huggingface_cache(tmp_path: Path) -> None:
    data = tmp_path / "dataset" / "data.jsonl"
    cache = tmp_path / "dataset" / ".cache" / "huggingface" / "tree.json"
    data.parent.mkdir(parents=True)
    cache.parent.mkdir(parents=True)
    data.write_text("{}\n", encoding="utf-8")
    cache.write_text("{}\n", encoding="utf-8")
    assert discover_metadata_files([tmp_path]) == [data.resolve()]


def test_failed_index_rebuild_preserves_previous_database(
    tmp_path: Path, monkeypatch
) -> None:
    source = tmp_path / "SWE-rebench-V2" / "data.jsonl"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(row()) + "\n", encoding="utf-8")
    database = tmp_path / "index.sqlite3"
    build_index([source.parent], {"SWE-rebench-V2": "rev"}, database)

    def interrupted_rows(_path):
        raise RuntimeError("interrupted rebuild")
        yield  # pragma: no cover

    monkeypatch.setattr(index_module, "iter_metadata_rows", interrupted_rows)
    with pytest.raises(RuntimeError, match="interrupted rebuild"):
        build_index([source.parent], {"SWE-rebench-V2": "rev"}, database)

    selected = list(MetadataIndex(database).records_for_repo("owner/repo"))
    assert len(selected) == 1
    assert not list(tmp_path.glob(".index.sqlite3.*.building"))
