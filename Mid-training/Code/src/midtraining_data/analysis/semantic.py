"""Semantic, provenance-aware splitting for generated software-engineering data.

This module only cuts at structural boundaries already recorded by the data
builder. It never token-cuts a file, patch section, or commit. A document that
contains one indivisible unit larger than the limit is reported as unsplittable
instead of being silently truncated.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from ..utils import word_count


class SemanticSplitError(ValueError):
    """A structural unit cannot fit inside the requested token budget."""


@dataclass(slots=True, frozen=True)
class SemanticUnit:
    start: int
    end: int
    label: str
    group: int | None = None


@dataclass(slots=True, frozen=True)
class SemanticChunk:
    id: str
    text: str
    parent_id: str
    chunk_index: int
    byte_start: int
    byte_end: int
    tokens: int
    unit_labels: tuple[str, ...]


def iter_json_objects(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Read line-delimited or legacy pretty-printed JSON objects."""

    raw = path.read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    position = 0
    while position < len(raw):
        while position < len(raw) and raw[position].isspace():
            position += 1
        if position >= len(raw):
            return
        line = raw.count("\n", 0, position) + 1
        try:
            value, end = decoder.raw_decode(raw, position)
        except json.JSONDecodeError:
            raise ValueError(f"{path}:{line}: invalid JSON object") from None
        if not isinstance(value, dict):
            raise ValueError(f"{path}:{line}: expected a JSON object")
        yield line, value
        position = end


def _byte_to_char_table(text: str) -> dict[int, int]:
    result = {0: 0}
    byte_offset = 0
    for char_index, char in enumerate(text, 1):
        byte_offset += len(char.encode("utf-8"))
        result[byte_offset] = char_index
    return result


def _span_kind_set(spans: list[dict[str, Any]], start: int, end: int) -> set[str]:
    return {
        str(span.get("kind", "unknown"))
        for span in spans
        if int(span["start"]) < end and int(span["end"]) > start
    }


def _section_units(spans: list[dict[str, Any]], total_bytes: int) -> list[SemanticUnit]:
    sections = [
        int(span["start"]) for span in spans if span.get("kind") == "section_header"
    ]
    if not sections:
        return [SemanticUnit(0, total_bytes, "document")]
    sections = sorted(set([0, *sections, total_bytes]))
    units: list[SemanticUnit] = []
    for section_start, section_end in zip(sections, sections[1:]):
        headers = sorted(
            int(span["start"])
            for span in spans
            if span.get("kind") == "file_header"
            and section_start <= int(span["start"]) < section_end
        )
        if not headers:
            units.append(
                SemanticUnit(
                    section_start,
                    section_end,
                    "+".join(sorted(_span_kind_set(spans, section_start, section_end))),
                )
            )
            continue
        boundaries = [section_start, *headers, section_end]
        for index, (start, end) in enumerate(zip(boundaries, boundaries[1:])):
            if end <= start:
                continue
            kinds = _span_kind_set(spans, start, end)
            # Keep the section heading attached to its first file. This means
            # every repository/context block remains self-describing.
            label = "file" if "file_header" in kinds else "+".join(sorted(kinds))
            units.append(SemanticUnit(start, end, label or "section"))
    return _merge_adjacent_headers(units)


def _merge_adjacent_headers(units: list[SemanticUnit]) -> list[SemanticUnit]:
    result: list[SemanticUnit] = []
    for unit in units:
        if result and unit.label in {"section_header", "section"}:
            previous = result[-1]
            result[-1] = SemanticUnit(
                previous.start, unit.end, f"{previous.label}+{unit.label}"
            )
        else:
            result.append(unit)
    return result


def _evolution_units(
    spans: list[dict[str, Any]], total_bytes: int
) -> list[SemanticUnit]:
    commits = sorted(
        int(span["start"]) for span in spans if span.get("kind") == "commit_header"
    )
    if not commits:
        return _section_units(spans, total_bytes)
    final_state = [
        int(span["start"]) for span in spans if span.get("kind") == "final_state"
    ]
    final_start = min(final_state) if final_state else total_bytes
    preceding_section = [
        int(span["start"])
        for span in spans
        if span.get("kind") == "section_header"
        and commits[-1] < int(span["start"]) <= final_start
    ]
    final_boundary = min(preceding_section) if preceding_section else final_start
    boundaries = [0, *commits, final_boundary, total_bytes]
    boundaries = sorted(set(boundaries))
    units: list[SemanticUnit] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if end <= start:
            continue
        kinds = _span_kind_set(spans, start, end)
        if "commit_header" in kinds:
            label = "commit"
        elif "final_state" in kinds:
            label = "final_state"
        else:
            label = "initial_state"
        units.append(SemanticUnit(start, end, label))
    return units


def semantic_units(
    subtype: str,
    spans: list[dict[str, Any]],
    total_bytes: int,
    attributes: dict[str, Any] | None = None,
) -> list[SemanticUnit]:
    if subtype in {"diff_evolution", "code_evolution"}:
        return _evolution_units(spans, total_bytes)
    units = _section_units(spans, total_bytes)
    if subtype != "repository" or not attributes:
        return units
    ranges = attributes.get("component_ranges")
    if not isinstance(ranges, list):
        return units
    file_groups: list[int] = []
    for component in ranges:
        if isinstance(component, dict) and isinstance(component.get("files"), list):
            file_groups.extend(
                [int(component.get("component_index", 0))] * len(component["files"])
            )
    result: list[SemanticUnit] = []
    file_index = 0
    for unit in units:
        if unit.label == "file":
            group = file_groups[file_index] if file_index < len(file_groups) else None
            file_index += 1
            result.append(SemanticUnit(unit.start, unit.end, unit.label, group))
        else:
            result.append(unit)
    return result


def _token_count(tokenizer: Any, text: str) -> int:
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def _unit_token_estimates(
    tokenizer: Any, text: str, units: list[SemanticUnit], table: dict[int, int]
) -> list[int]:
    """Count original-token offsets once, conservatively per structural unit."""

    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    estimates: list[int] = []
    offsets = [tuple(pair) for pair in encoded["offset_mapping"]]
    for unit in units:
        start, end = table[unit.start], table[unit.end]
        estimates.append(
            sum(1 for left, right in offsets if left < end and right > start)
        )
    return estimates


def split_semantically(
    text: str,
    sample_id: str,
    subtype: str,
    spans: list[dict[str, Any]],
    tokenizer: Any,
    max_tokens: int,
    attributes: dict[str, Any] | None = None,
) -> list[SemanticChunk]:
    """Greedily pack contiguous structural units without crossing boundaries."""

    if max_tokens < 1:
        raise ValueError("max_tokens must be positive")
    total_bytes = len(text.encode("utf-8"))
    units = semantic_units(subtype, spans, total_bytes, attributes)
    table = _byte_to_char_table(text)
    if any(unit.start not in table or unit.end not in table for unit in units):
        raise SemanticSplitError(
            f"structural boundary is not a UTF-8 boundary: {sample_id}"
        )
    chunks: list[SemanticChunk] = []
    current: list[SemanticUnit] = []
    estimates = _unit_token_estimates(tokenizer, text, units, table)

    def emit(units_to_emit: list[SemanticUnit]) -> None:
        if not units_to_emit:
            return
        byte_start, byte_end = units_to_emit[0].start, units_to_emit[-1].end
        piece = text[table[byte_start] : table[byte_end]]
        count = _token_count(tokenizer, piece)
        if count > max_tokens:
            if len(units_to_emit) == 1:
                labels = ", ".join(unit.label for unit in units_to_emit)
                raise SemanticSplitError(
                    f"{sample_id}: indivisible semantic unit(s) [{labels}] have "
                    f"{count} tokens > {max_tokens}"
                )
            midpoint = max(1, len(units_to_emit) // 2)
            emit(units_to_emit[:midpoint])
            emit(units_to_emit[midpoint:])
            return
        index = len(chunks)
        chunks.append(
            SemanticChunk(
                sample_id if len(units) == 1 else f"{sample_id}::semantic-{index:05d}",
                piece,
                sample_id,
                index,
                byte_start,
                byte_end,
                count,
                tuple(unit.label for unit in units_to_emit),
            )
        )

    def flush() -> None:
        if not current:
            return
        emit(current.copy())
        current.clear()

    estimated_current = 0
    for unit, estimate in zip(units, estimates):
        if unit.end <= unit.start:
            continue
        if (
            current
            and unit.group is not None
            and current[-1].group is not None
            and unit.group != current[-1].group
        ):
            flush()
            estimated_current = 0
        if current and estimated_current + estimate > max_tokens:
            flush()
        current.append(unit)
        estimated_current = (
            estimate if len(current) == 1 else estimated_current + estimate
        )
        if estimated_current > max_tokens and len(current) == 1:
            flush()
            estimated_current = 0
    flush()
    if not chunks:
        return [SemanticChunk(sample_id, text, sample_id, 0, 0, total_bytes, 0, ())]
    if b"".join(chunk.text.encode("utf-8") for chunk in chunks) != text.encode("utf-8"):
        raise AssertionError(f"semantic splitter lost text for {sample_id}")
    return chunks


def project_loss_spans(
    spans: list[dict[str, Any]], byte_start: int, byte_end: int
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for span in spans:
        start, end = int(span["start"]), int(span["end"])
        left, right = max(start, byte_start), min(end, byte_end)
        if right <= left:
            continue
        result.append(
            {
                "start": left - byte_start,
                "end": right - byte_start,
                "loss": bool(span["loss"]),
                "kind": span.get("kind", "unknown"),
            }
        )
    if not result and byte_end > byte_start:
        raise SemanticSplitError("chunk has no projected loss spans")
    return result


def build_chunk_auxiliary(
    source_auxiliary: dict[str, Any],
    chunk: SemanticChunk,
    spans: list[dict[str, Any]],
) -> dict[str, Any]:
    raw = chunk.text.encode("utf-8")
    projected = project_loss_spans(spans, chunk.byte_start, chunk.byte_end)
    output = dict(source_auxiliary)
    output["id"] = chunk.id
    output["characters"] = len(chunk.text)
    output["words"] = word_count(chunk.text)
    output["utf8_bytes"] = len(raw)
    output["loss_utf8_bytes"] = sum(
        span["end"] - span["start"] for span in projected if span["loss"]
    )
    output["text_sha256"] = hashlib.sha256(raw).hexdigest()
    output["loss_spans"] = projected
    attrs = dict(output.get("attributes") or {})
    attrs.update(
        {
            "semantic_split": True,
            "parent_id": chunk.parent_id,
            "chunk_index": chunk.chunk_index,
            "chunk_tokens": chunk.tokens,
            "chunk_byte_start": chunk.byte_start,
            "chunk_byte_end": chunk.byte_end,
            "semantic_units": list(chunk.unit_labels),
        }
    )
    output["attributes"] = attrs
    return output
