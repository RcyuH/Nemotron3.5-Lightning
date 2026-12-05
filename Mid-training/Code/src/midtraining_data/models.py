from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from .utils import repo_key, sha256_text, stable_digest


@dataclass(slots=True)
class SourceRecord:
    source_dataset: str
    source_revision: str
    source_path: str
    row_index: int
    instance_id: str
    repo: str
    base_commit: str
    pull_number: int | None
    created_at: str | None
    programming_language: str | None
    license: str | None
    patch: str
    test_patch: str
    problem_statement: str
    pr_description: str
    hints_text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def repo_key(self) -> str:
        return repo_key(self.repo)

    @property
    def patch_hash(self) -> str:
        return sha256_text(self.patch)

    @property
    def task_key(self) -> str:
        pull = self.pull_number if self.pull_number is not None else self.instance_id
        return f"{self.repo_key}#{pull}"

    @property
    def record_id(self) -> str:
        return stable_digest(
            self.source_dataset,
            self.source_revision,
            self.instance_id,
            self.repo_key,
            self.base_commit,
            self.patch_hash,
        )


@dataclass(slots=True, frozen=True)
class FileChange:
    old_path: str | None
    new_path: str | None
    status: Literal["added", "modified", "deleted", "renamed"]
    before: bytes | None
    after: bytes | None
    new_line_ranges: tuple[tuple[int, int], ...] = ()

    @property
    def path(self) -> str:
        return self.new_path or self.old_path or ""


@dataclass(slots=True)
class PatchApplication:
    base_commit: str
    result_tree: str
    patch_text: str
    changes: list[FileChange]
    verification_level: str = "applies_to_base"


@dataclass(slots=True, frozen=True)
class LossSpan:
    start: int
    end: int
    loss: bool
    kind: str


@dataclass(slots=True)
class BuiltDocument:
    id: str
    text: str
    subtype: str
    source: dict[str, Any]
    spans: list[LossSpan]
    attributes: dict[str, Any] = field(default_factory=dict)

    def final_record(self) -> dict[str, str]:
        return {"id": self.id, "text": self.text}
