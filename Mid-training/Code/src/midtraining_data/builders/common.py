from __future__ import annotations

from pathlib import PurePosixPath

from ..filters import contains_secret, decode_text, looks_generated
from ..git.repository import GitRepository


class BuildRejected(ValueError):
    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def read_eligible_text(
    repo: GitRepository,
    treeish: str,
    path: str,
    *,
    max_file_bytes: int,
    exclude_secrets: bool,
) -> str | None:
    data = repo.read_blob(treeish, path)
    if data is None:
        return None
    text = decode_text(data, max_bytes=max_file_bytes)
    if text is None or looks_generated(path, text):
        return None
    if exclude_secrets and contains_secret(text):
        return None
    return text


def top_level_readme(paths: list[str]) -> str | None:
    candidates = [
        path
        for path in paths
        if len(PurePosixPath(path).parts) == 1
        and PurePosixPath(path).name.casefold().startswith("readme")
    ]
    return (
        min(candidates, key=lambda value: (len(value), value.casefold()))
        if candidates
        else None
    )
