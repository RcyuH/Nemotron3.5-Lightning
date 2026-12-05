from __future__ import annotations

import json
import os
import tempfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..models import BuiltDocument
from ..utils import json_dumps_line, safe_slug, sha256_text, stable_digest, text_stats


SUBTYPE_PATHS = {
    "issue_pr": Path("issue_pr"),
    "repository": Path("repository"),
    "diff_multi_file": Path("diff/multi_file"),
    "diff_evolution": Path("diff/code_evolution"),
}


class RepositoryTransaction:
    def __init__(self, repository: str, final_root: Path, auxiliary_root: Path):
        self.repository = repository
        self.final_root = final_root.resolve()
        self.auxiliary_root = auxiliary_root.resolve()
        self._documents: dict[str, BuiltDocument] = {}

    def add(self, document: BuiltDocument) -> None:
        if document.subtype not in SUBTYPE_PATHS:
            raise ValueError(f"Unsupported subtype: {document.subtype}")
        existing = self._documents.get(document.id)
        if existing and existing.text != document.text:
            raise ValueError(
                f"Document ID collision with different content: {document.id}"
            )
        self._documents[document.id] = document

    def commit(self) -> dict[str, Any]:
        grouped: dict[str, list[BuiltDocument]] = defaultdict(list)
        for document in self._documents.values():
            grouped[document.subtype].append(document)
        output_files: list[dict[str, Any]] = []
        for subtype, documents in sorted(grouped.items()):
            documents.sort(key=lambda document: document.id)
            relative = SUBTYPE_PATHS[subtype]
            stem = f"part-{safe_slug(self.repository)}-{stable_digest(self.repository, subtype, length=12)}"
            final_path = self.final_root / relative / f"{stem}.jsonl"
            sidecar_path = (
                self.auxiliary_root / "provenance" / relative / f"{stem}.jsonl"
            )
            final_lines: list[str] = []
            sidecar_lines: list[str] = []
            for document in documents:
                record = document.final_record()
                if set(record) != {"id", "text"} or not all(
                    isinstance(value, str) for value in record.values()
                ):
                    raise ValueError(f"Invalid final record: {document.id}")
                final_lines.append(json_dumps_line(record))
                stats = text_stats(document.text)
                loss_bytes = sum(
                    span.end - span.start for span in document.spans if span.loss
                )
                sidecar_lines.append(
                    json_dumps_line(
                        {
                            "id": document.id,
                            "subtype": document.subtype,
                            "text_sha256": sha256_text(document.text),
                            **stats,
                            "loss_utf8_bytes": loss_bytes,
                            "source": document.source,
                            "attributes": document.attributes,
                            "loss_spans": [asdict(span) for span in document.spans],
                        }
                    )
                )
            final_text = "\n".join(final_lines) + "\n"
            sidecar_text = "\n".join(sidecar_lines) + "\n"
            _atomic_replace(final_path, final_text)
            _atomic_replace(sidecar_path, sidecar_text)
            output_files.append(
                {
                    "subtype": subtype,
                    "records": len(documents),
                    "path": str(final_path),
                    "sha256": sha256_text(final_text),
                    "sidecar_path": str(sidecar_path),
                    "sidecar_sha256": sha256_text(sidecar_text),
                }
            )
        return {
            "repository": self.repository,
            "documents": len(self._documents),
            "counts": dict(
                Counter(document.subtype for document in self._documents.values())
            ),
            "outputs": output_files,
        }


def _atomic_replace(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def validate_output_tree(final_root: Path, auxiliary_root: Path) -> dict[str, Any]:
    seen: dict[str, str] = {}
    counts: Counter[str] = Counter()
    failures: list[str] = []
    for path in sorted(final_root.rglob("*.jsonl")):
        relative = path.relative_to(final_root)
        sidecar = auxiliary_root / "provenance" / relative
        if not sidecar.is_file():
            failures.append(f"missing sidecar: {relative}")
            continue
        sidecars: dict[str, dict[str, Any]] = {}
        with sidecar.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    value = json.loads(line)
                    sidecars[value["id"]] = value
                except (KeyError, json.JSONDecodeError) as exc:
                    failures.append(f"invalid sidecar {sidecar}:{line_number}: {exc}")
        final_ids: set[str] = set()
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    failures.append(f"invalid JSON {path}:{line_number}: {exc}")
                    continue
                if (
                    set(value) != {"id", "text"}
                    or not isinstance(value["id"], str)
                    or not isinstance(value["text"], str)
                ):
                    failures.append(f"invalid record shape {path}:{line_number}")
                    continue
                document_id = value["id"]
                final_ids.add(document_id)
                digest = sha256_text(value["text"])
                if document_id in seen:
                    qualifier = (
                        "different content"
                        if seen[document_id] != digest
                        else "identical content"
                    )
                    failures.append(f"duplicate ID ({qualifier}): {document_id}")
                seen[document_id] = digest
                metadata = sidecars.get(document_id)
                if metadata is None:
                    failures.append(f"missing provenance for {document_id}")
                    continue
                if metadata.get("text_sha256") != digest:
                    failures.append(f"text checksum mismatch for {document_id}")
                byte_length = len(value["text"].encode("utf-8"))
                spans = metadata.get("loss_spans", [])
                expected_start = 0
                for span in spans:
                    if not (0 <= span["start"] <= span["end"] <= byte_length):
                        failures.append(f"invalid loss span for {document_id}")
                        break
                    if span["start"] != expected_start:
                        failures.append(
                            f"loss spans are not contiguous for {document_id}"
                        )
                        break
                    expected_start = span["end"]
                if spans and expected_start != byte_length:
                    failures.append(f"loss spans do not cover text for {document_id}")
                counts[metadata.get("subtype", "unknown")] += 1
        for orphan_id in sorted(set(sidecars) - final_ids):
            failures.append(f"orphan provenance for {orphan_id}")
    return {
        "valid": not failures,
        "records": len(seen),
        "counts": dict(counts),
        "failures": failures,
    }
