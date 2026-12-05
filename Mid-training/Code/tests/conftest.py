from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import pytest


def git(path: Path, *args: str, input_bytes: bytes | None = None) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(path), *args],
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.decode())
    return result.stdout


@dataclass
class GitFixture:
    path: Path
    base: str
    target: str
    patch: str


@pytest.fixture()
def git_fixture(tmp_path: Path) -> GitFixture:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "Test User")
    git(repo, "config", "user.email", "test@example.invalid")
    (repo / "README.md").write_text(
        "# Fixture\nA small repository.\n", encoding="utf-8"
    )
    (repo / "a.py").write_text(
        "from b import value\n\ndef result():\n    return value\n", encoding="utf-8"
    )
    (repo / "b.py").write_text("value = 1\n", encoding="utf-8")
    (repo / "independent.py").write_text("answer = 42\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "initial state")
    base = git(repo, "rev-parse", "HEAD").decode().strip()

    (repo / "a.py").write_text(
        "from b import value\n\ndef result():\n    return value + 1\n", encoding="utf-8"
    )
    (repo / "b.py").write_text("value = 2\n", encoding="utf-8")
    patch = git(repo, "diff", "--binary", "--full-index").decode()
    git(repo, "add", "a.py", "b.py")
    git(repo, "commit", "-q", "-m", "update connected values")
    target = git(repo, "rev-parse", "HEAD").decode().strip()
    return GitFixture(path=repo, base=base, target=target, patch=patch)
