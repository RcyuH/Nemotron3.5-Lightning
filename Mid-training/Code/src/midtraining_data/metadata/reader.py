from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq


SUPPORTED_SUFFIXES = {".parquet", ".jsonl", ".ndjson", ".json"}


def discover_metadata_files(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for root in paths:
        if root.is_file() and root.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(root.resolve())
        elif root.is_dir():
            files.extend(
                path.resolve()
                for path in root.rglob("*")
                if path.is_file()
                and path.suffix.lower() in SUPPORTED_SUFFIXES
                and not any(
                    part.startswith(".") for part in path.relative_to(root).parts
                )
            )
    return sorted(set(files))


def iter_metadata_rows(
    path: Path, batch_size: int = 512
) -> Iterator[tuple[int, dict[str, Any]]]:
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        row_index = 0
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size):
            for row in batch.to_pylist():
                yield row_index, row
                row_index += 1
        return

    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as stream:
            for row_index, line in enumerate(stream):
                if line.strip():
                    value = json.loads(line)
                    if not isinstance(value, dict):
                        raise ValueError(
                            f"Expected JSON object at {path}:{row_index + 1}"
                        )
                    yield row_index, value
        return

    if suffix == ".json":
        value = json.loads(path.read_text(encoding="utf-8"))
        rows = (
            value
            if isinstance(value, list)
            else value.get("data")
            if isinstance(value, dict)
            else None
        )
        if not isinstance(rows, list):
            raise ValueError(f'Expected a JSON list or {{"data": [...]}} in {path}')
        for row_index, row in enumerate(rows):
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}[{row_index}]")
            yield row_index, row
        return

    raise ValueError(f"Unsupported metadata file: {path}")


def infer_dataset_name(path: Path) -> str:
    lowered = str(path).casefold()
    if "swe-rebench-v2-prs" in lowered:
        return "SWE-rebench-V2-PRs"
    if "swe-rebench-v2" in lowered:
        return "SWE-rebench-V2"
    return path.parent.name or path.stem
