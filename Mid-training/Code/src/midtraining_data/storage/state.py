from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..utils import atomic_write_json, safe_slug, stable_digest


class StateStore:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def path_for(self, repository: str) -> Path:
        return (
            self.root
            / "repositories"
            / f"{safe_slug(repository)}-{stable_digest(repository, length=10)}.json"
        )

    def read(self, repository: str) -> dict[str, Any] | None:
        path = self.path_for(repository)
        if not path.is_file():
            return None
        import json

        return json.loads(path.read_text(encoding="utf-8"))

    def update(self, repository: str, status: str, **details: Any) -> None:
        previous = self.read(repository) or {}
        history = list(previous.get("history", []))
        history.append(
            {
                "status": status,
                "time": datetime.now(timezone.utc).isoformat(),
                **details,
            }
        )
        atomic_write_json(
            self.path_for(repository),
            {
                "repository": repository,
                "status": status,
                "details": details,
                "history": history,
            },
        )
