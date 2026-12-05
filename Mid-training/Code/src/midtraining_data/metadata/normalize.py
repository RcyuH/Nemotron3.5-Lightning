from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..models import SourceRecord
from ..utils import canonical_repo


SHA_RE = re.compile(r"^[0-9a-fA-F]{7,64}$")
PR_URL_RE = re.compile(r"/pull/(\d+)(?:/|$)")
INSTANCE_PR_RE = re.compile(r"-(\d+)$")


def _string(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _pull_number(row: dict[str, Any], instance_id: str) -> int | None:
    explicit = row.get("pull_number")
    if explicit is not None and str(explicit).strip():
        number = int(explicit)
        return number if number > 0 else None
    meta = row.get("meta") or {}
    if isinstance(meta, dict):
        match = PR_URL_RE.search(_string(meta.get("pr_url")))
        if match:
            return int(match.group(1))
    match = INSTANCE_PR_RE.search(instance_id)
    return int(match.group(1)) if match else None


def normalize_row(
    row: dict[str, Any],
    *,
    source_dataset: str,
    source_revision: str,
    source_path: Path,
    row_index: int,
) -> SourceRecord:
    repo = canonical_repo(_string(row.get("repo")))
    instance_id = _string(row.get("instance_id")).strip()
    if not instance_id:
        raise ValueError("missing instance_id")
    base_commit = _string(row.get("base_commit")).strip()
    if not SHA_RE.fullmatch(base_commit):
        raise ValueError(f"invalid base_commit: {base_commit!r}")
    patch = _string(row.get("patch"))
    if not patch.strip():
        raise ValueError("empty patch")
    metadata = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return SourceRecord(
        source_dataset=source_dataset,
        source_revision=source_revision,
        source_path=str(source_path),
        row_index=row_index,
        instance_id=instance_id,
        repo=repo,
        base_commit=base_commit.lower(),
        pull_number=_pull_number(row, instance_id),
        created_at=_string(row.get("created_at")).strip() or None,
        programming_language=_string(row.get("language")).strip() or None,
        license=_string(row.get("license")).strip() or None,
        patch=patch,
        test_patch=_string(row.get("test_patch")),
        problem_statement=_string(row.get("problem_statement")),
        pr_description=_string(row.get("pr_description")),
        hints_text=_string(row.get("hints_text")),
        metadata=metadata,
    )
