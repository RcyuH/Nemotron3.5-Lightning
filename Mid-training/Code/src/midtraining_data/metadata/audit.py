from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

from .normalize import normalize_row
from .reader import discover_metadata_files, infer_dataset_name, iter_metadata_rows


def audit_metadata(paths: list[Path], revisions: dict[str, str]) -> dict[str, Any]:
    files = discover_metadata_files(paths)
    datasets: Counter[str] = Counter()
    repos: set[str] = set()
    tasks: set[str] = set()
    languages: Counter[str] = Counter()
    licenses: Counter[str] = Counter()
    rejected: Counter[str] = Counter()
    schemas: dict[str, list[str]] = {}

    for path in files:
        dataset = infer_dataset_name(path)
        revision = revisions.get(dataset, "UNPINNED")
        for row_index, row in iter_metadata_rows(path):
            schemas.setdefault(str(path), sorted(row))
            try:
                record = normalize_row(
                    row,
                    source_dataset=dataset,
                    source_revision=revision,
                    source_path=path,
                    row_index=row_index,
                )
            except (TypeError, ValueError) as exc:
                rejected[str(exc).split(":", 1)[0]] += 1
                continue
            datasets[dataset] += 1
            repos.add(record.repo_key)
            tasks.add(record.task_key)
            languages[record.programming_language or "unknown"] += 1
            licenses[record.license or "unknown"] += 1

    return {
        "files": [str(path) for path in files],
        "file_count": len(files),
        "accepted_rows": sum(datasets.values()),
        "unique_repositories": len(repos),
        "unique_tasks": len(tasks),
        "datasets": dict(datasets.most_common()),
        "programming_languages": dict(languages.most_common()),
        "licenses": dict(licenses.most_common()),
        "rejected": dict(rejected.most_common()),
        "schemas": schemas,
        "unpinned_datasets": sorted(
            name for name in datasets if revisions.get(name) in {None, "UNPINNED"}
        ),
    }
