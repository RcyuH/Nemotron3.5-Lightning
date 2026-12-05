from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Iterable


def stable_digest(*parts: object, length: int = 24) -> str:
    hasher = hashlib.sha256()
    for part in parts:
        value = part if isinstance(part, bytes) else str(part).encode("utf-8")
        hasher.update(len(value).to_bytes(8, "big"))
        hasher.update(value)
    return hasher.hexdigest()[:length]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(text.split())


def text_stats(text: str) -> dict[str, int]:
    return {
        "words": word_count(text),
        "characters": len(text),
        "utf8_bytes": len(text.encode("utf-8")),
    }


def estimate_tokens(text: str) -> int:
    """Fast upper-ish estimate that works better than words alone for source code."""
    if not text:
        return 0
    return max(word_count(text), (len(text.encode("utf-8")) + 3) // 4)


def canonical_repo(repo: str) -> str:
    value = repo.strip().strip("/")
    if value.endswith(".git"):
        value = value[:-4]
    if not re.fullmatch(r"[^/\s]+/[^/\s]+", value):
        raise ValueError(f"Invalid owner/repository value: {repo!r}")
    return value


def repo_key(repo: str) -> str:
    return canonical_repo(repo).casefold()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "__", value).strip("._-")
    if not slug:
        raise ValueError(f"Cannot create safe slug from {value!r}")
    return slug


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_text(
        path,
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
    )


def json_dumps_line(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def merge_ranges(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    output: list[list[int]] = []
    for start, end in sorted(ranges):
        if end <= start:
            continue
        if output and start <= output[-1][1]:
            output[-1][1] = max(output[-1][1], end)
        else:
            output.append([start, end])
    return [(start, end) for start, end in output]
