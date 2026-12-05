from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any


def corpus_report(final_root: Path, auxiliary_root: Path) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    words: Counter[str] = Counter()
    bytes_: Counter[str] = Counter()
    loss_bytes: Counter[str] = Counter()
    languages: Counter[str] = Counter()
    repositories: set[str] = set()
    for path in sorted((auxiliary_root / "provenance").rglob("*.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                value = json.loads(line)
                subtype = value.get("subtype", "unknown")
                counts[subtype] += 1
                words[subtype] += int(value.get("words", 0))
                bytes_[subtype] += int(value.get("utf8_bytes", 0))
                loss_bytes[subtype] += int(value.get("loss_utf8_bytes", 0))
                language = value.get("attributes", {}).get("natural_language")
                if language:
                    languages[language] += 1
                repository = value.get("source", {}).get("repository")
                if repository:
                    repositories.add(repository.casefold())
    return {
        "records": sum(counts.values()),
        "repositories": len(repositories),
        "by_subtype": {
            subtype: {
                "records": counts[subtype],
                "words": words[subtype],
                "utf8_bytes": bytes_[subtype],
                "loss_utf8_bytes": loss_bytes[subtype],
            }
            for subtype in sorted(counts)
        },
        "natural_languages": dict(languages.most_common()),
        "final_root": str(final_root),
    }
