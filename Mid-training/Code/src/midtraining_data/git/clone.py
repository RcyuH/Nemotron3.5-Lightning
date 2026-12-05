from __future__ import annotations

import json
import shutil
from pathlib import Path

from ..utils import atomic_write_json, safe_slug, stable_digest
from .runner import run_git


OWNER_MARKER = ".midtraining-data-owner.json"


class CloneManager:
    def __init__(
        self,
        root: Path,
        *,
        timeout: int = 1800,
        min_free_disk_bytes: int | None = None,
        disk_budget_bytes: int | None = None,
    ):
        self.root = root.resolve()
        self.timeout = timeout
        self.min_free_disk_bytes = min_free_disk_bytes
        self.disk_budget_bytes = disk_budget_bytes
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, repo: str) -> Path:
        return self.root / f"{safe_slug(repo)}-{stable_digest(repo, length=10)}"

    def clone(self, repo: str) -> Path:
        self.assert_budget()
        target = self.path_for(repo)
        if target.exists():
            self._verify_owned(target, repo)
            return target
        url = f"https://github.com/{repo}.git"
        run_git(
            None,
            [
                "clone",
                "--filter=blob:none",
                "--no-checkout",
                "--no-tags",
                "--config",
                "core.hooksPath=/dev/null",
                url,
                str(target),
            ],
            timeout=self.timeout,
        )
        atomic_write_json(
            target / OWNER_MARKER, {"repository": repo, "owner": "midtraining-data"}
        )
        self.assert_budget(target)
        return target

    def assert_budget(self, target: Path | None = None) -> None:
        free = shutil.disk_usage(self.root).free
        if self.min_free_disk_bytes is not None and free < self.min_free_disk_bytes:
            raise RuntimeError(
                f"Free disk below configured minimum: {free} < {self.min_free_disk_bytes}"
            )
        if target is not None and self.disk_budget_bytes is not None:
            size = sum(
                path.stat().st_size for path in target.rglob("*") if path.is_file()
            )
            if size > self.disk_budget_bytes:
                raise RuntimeError(
                    f"Clone exceeded configured disk budget: {size} > {self.disk_budget_bytes}"
                )

    def cleanup(self, repo: str) -> None:
        target = self.path_for(repo)
        if not target.exists():
            return
        self._verify_owned(target, repo)
        resolved = target.resolve()
        if (
            resolved.parent != self.root
            or resolved == self.root
            or resolved.is_symlink()
        ):
            raise RuntimeError(f"Refusing unsafe clone cleanup: {resolved}")
        shutil.rmtree(resolved)

    @staticmethod
    def _verify_owned(path: Path, repo: str) -> None:
        marker = path / OWNER_MARKER
        if not marker.is_file():
            raise RuntimeError(f"Clone path exists without ownership marker: {path}")
        value = json.loads(marker.read_text(encoding="utf-8"))
        if value.get("owner") != "midtraining-data" or value.get("repository") != repo:
            raise RuntimeError(f"Clone ownership mismatch: {path}")
